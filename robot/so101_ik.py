"""Safety-checked IK + motion planning for the SO-101 (MuJoCo Menagerie model).

Pipeline (each stage can reject the motion; nothing is "silently best effort"):
    1. ik()               damped least squares, step-limited, limit margins, null-space
                          pull towards the seed so the arm moves as little as possible
    2. check_pose()       joint limits (with margin), self/floor collision with a
                          clearance margin, tip above the table, gravity torque budget
    3. plan_trajectory()  smooth quintic joint-space motion, capped velocity/acceleration
    4. check_trajectory() every waypoint goes through check_pose()
    5. simulate()         runs the trajectory through the position-servo actuators with
                          full physics (gravity, joint friction, actuator force limits)

All angles are radians internally. The same plan() output (a time-stamped joint
trajectory) is what would later be streamed to the real arm.
"""
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).parent
SCENE = HERE / "robotstudio_so101/task3_scene.xml"

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
N = len(ARM_JOINTS)

# Compact, collision-free pose (>=15 mm clearance) used as the sim's start/home.
# NOT the zero pose: q = 0 is the arm stretched out horizontally at full reach.
# When moving to hardware, the start pose is read from the arm instead.
REST = np.radians([0.0, -90.0, 60.0, 75.0, 0.0])

# Pose the REAL arm goes to first, out of its folded rest. Same side as the real
# rest (wrist negative) so leaving rest is a short ~25 deg move, not a wrist flip.
READY = np.radians([0.0, -80.0, 75.0, -75.0, 0.0])


@dataclass
class Limits:
    joint_margin: float = np.radians(5)       # stay this far inside each joint range
    clearance: float = 0.015                  # m, min gap between colliding geoms (self + floor)
    min_tip_z: float = 0.02                   # m, tip must stay this high above the table
    max_torque_frac: float = 0.6              # static gravity torque / servo force limit
    max_vel: float = np.radians(30)           # rad/s per joint
    max_acc: float = np.radians(60)           # rad/s^2 per joint
    dt: float = 0.02                          # s, trajectory sample period (50 Hz)


@dataclass
class IKResult:
    q: np.ndarray
    success: bool
    error: float                              # m, final tip position error
    iterations: int
    reason: str = ""


@dataclass
class Plan:
    ok: bool
    q_goal: np.ndarray | None = None
    times: np.ndarray | None = None
    traj: np.ndarray | None = None            # (T, N) joint positions
    ik: IKResult | None = None
    problems: list = field(default_factory=list)


def load_model(scene):
    """Load normally; if MuJoCo can't open the path itself (Windows Python on a
    \\\\wsl.localhost\\ path), read the files in Python and load from memory."""
    try:
        return mujoco.MjModel.from_xml_path(str(scene))
    except ValueError:
        scene = Path(scene)
        assets = {p.relative_to(scene.parent).as_posix(): p.read_bytes()
                  for p in scene.parent.rglob("*") if p.is_file()}
        return mujoco.MjModel.from_xml_string(scene.read_text(), assets)


class SO101:
    def __init__(self, scene=SCENE, limits=None):
        self.model = load_model(scene)
        self.data = mujoco.MjData(self.model)
        self.lim = limits or Limits()
        self.ee = self.model.site("gripperframe").id
        self.qadr = np.array([self.model.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.dofadr = np.array([self.model.joint(j).dofadr[0] for j in ARM_JOINTS])
        self.act = np.array([self.model.actuator(j).id for j in ARM_JOINTS])
        rng = np.array([self.model.joint(j).range for j in ARM_JOINTS])
        self.lo = rng[:, 0] + self.lim.joint_margin
        self.hi = rng[:, 1] - self.lim.joint_margin
        self.force_limit = np.abs(self.model.actuator_forcerange[self.act]).max(axis=1)
        # MuJoCo reports a contact when dist < margin1 + margin2, so half each.
        self.model.geom_margin[:] = self.lim.clearance / 2
        self.pairs = self._self_collision_pairs()
        # Workspace bound: max tip distance from a fixed point on the pan axis at
        # shoulder height, sampled over the (margin-reduced) joint ranges.
        self._set(np.zeros(N))
        pan = self.model.joint("shoulder_pan")
        lift_z = self.data.xanchor[self.model.joint("shoulder_lift").id][2]
        self.ws_center = np.array([*self.data.xanchor[pan.id][:2], lift_z])
        rng = np.random.default_rng(0)
        self.ws_radius = max(np.linalg.norm(self.fk(q) - self.ws_center)
                             for q in rng.uniform(self.lo, self.hi, size=(1000, N)))

    # ---------- kinematics ----------
    def _set(self, q):
        self.data.qpos[:] = 0
        self.data.qvel[:] = 0
        self.data.qpos[self.qadr] = q
        mujoco.mj_forward(self.model, self.data)

    def _kin(self, q):
        """Kinematics only (no collision detection): what IK needs, ~10x cheaper."""
        self.data.qpos[:] = 0
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)          # needed by mj_jacSite

    def fk(self, q):
        self._kin(q)
        return self.data.site_xpos[self.ee].copy()

    def jacobian(self, q):
        self._kin(q)
        jacp = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, None, self.ee)
        return jacp[:, self.dofadr]

    @staticmethod
    def manipulability(J):
        return np.sqrt(max(np.linalg.det(J @ J.T), 0.0))

    def ik(self, target, q_seed, tol=5e-4, max_iter=300,
           max_step=np.radians(5), lam_max=0.05, w_thresh=4e-3, k_null=0.1):
        """Damped least squares. Damping grows smoothly as the arm nears a
        singularity, so joint steps stay bounded instead of blowing up like pinv.
        tol default 0.5 mm: finer than the real arm can achieve anyway."""
        target = np.asarray(target, float)
        q = np.clip(np.asarray(q_seed, float), self.lo, self.hi)
        q_pref = q.copy()
        err = np.inf
        for it in range(max_iter):
            e = target - self.fk(q)
            err = np.linalg.norm(e)
            if err < tol:
                return IKResult(q, True, err, it)
            J = self.jacobian(q)
            w = self.manipulability(J)
            lam = lam_max * (1 - w / w_thresh) ** 2 if w < w_thresh else 0.0
            J_pinv = J.T @ np.linalg.inv(J @ J.T + (lam ** 2 + 1e-9) * np.eye(3))
            dq = J_pinv @ e
            # secondary task: stay close to the seed (avoids needless wrist roll etc.)
            dq += (np.eye(N) - J_pinv @ J) @ (k_null * (q_pref - q))
            biggest = np.abs(dq).max()
            if biggest > max_step:
                dq *= max_step / biggest
            q = np.clip(q + dq, self.lo, self.hi)
        return IKResult(q, False, err, max_iter, f"did not converge: {err*1000:.1f} mm error left")

    # ---------- safety checks ----------
    def _self_collision_pairs(self):
        """Every two shapes of the arm that must stay apart, as two arrays of geom ids.
        Parts joined by a joint always touch, so those are left out. The fixed base has
        no collision shape in the model, so its visible shape is used. That one is slow to
        measure, so the upper arm is left out: it can't get within 30 mm of the base."""
        m = self.model
        base, upper_arm = m.body("base").id, m.body("upper_arm").id
        geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == base
                 or (m.geom_contype[g] and m.geom_bodyid[g] != 0)]

        def part(g):                                 # the moving part this shape is fixed to
            b = m.geom_bodyid[g]
            return base if b == base else m.body_weldid[b]

        def joined(a, b):
            return a == b or m.body_parentid[a] == b or m.body_parentid[b] == a or {a, b} == {base, upper_arm}

        pairs = [(g, h) for i, g in enumerate(geoms) for h in geoms[i + 1:] if not joined(part(g), part(h))]
        return np.array(pairs).T

    def closest_parts(self, limit):
        """(gap in m, part, part) for the closest two parts nearer than limit, or None.
        For the pose last set with _set(). Measured directly, because MuJoCo's contact list
        sometimes leaves out parts that are close but not touching."""
        m, d = self.model, self.data
        g1, g2 = self.pairs
        # quick first pass: put an upright box around every shape. The real gap is never
        # smaller than the gap between the boxes, so far-apart pairs can be skipped.
        R = d.geom_xmat.reshape(-1, 3, 3)
        middle = d.geom_xpos + (R @ m.geom_aabb[:, :3, None])[:, :, 0]
        half = (np.abs(R) @ m.geom_aabb[:, 3:, None])[:, :, 0]
        apart = (np.abs(middle[g1] - middle[g2]) - half[g1] - half[g2]).max(axis=1)
        best = None
        for a, b in zip(g1[apart < limit], g2[apart < limit]):
            gap = mujoco.mj_geomDistance(m, d, a, b, limit, None)
            if gap < limit and (best is None or gap < best[0]):
                best = (gap, m.body(m.geom_bodyid[a]).name, m.body(m.geom_bodyid[b]).name)
        return best

    def check_pose(self, q):
        """Return a list of problems with pose q (empty list = safe)."""
        problems = []
        q = np.asarray(q, float)
        bad = (q < self.lo - 1e-9) | (q > self.hi + 1e-9)
        for i in np.flatnonzero(bad):
            problems.append(f"{ARM_JOINTS[i]} at {np.degrees(q[i]):.1f} deg is outside "
                            f"[{np.degrees(self.lo[i]):.1f}, {np.degrees(self.hi[i]):.1f}] (incl. margin)")
        self._set(q)
        tip_z = self.data.site_xpos[self.ee][2]
        if tip_z < self.lim.min_tip_z:
            problems.append(f"tip at z={tip_z*1000:.0f} mm is below the {self.lim.min_tip_z*1000:.0f} mm table margin")
        # contacts cover the table, and are kept as a second opinion on the arm itself
        found = [(c.dist, self.model.body(self.model.geom_bodyid[c.geom1]).name,
                  self.model.body(self.model.geom_bodyid[c.geom2]).name)
                 for c in self.data.contact[:self.data.ncon]]
        clearance = 2 * self.model.geom_margin.max()         # so101_mirror.py sets the margin to 0
        closest = self.closest_parts(clearance)
        table = [f for f in found if "world" in f[1:]]
        arm = [f for f in found if "world" not in f[1:]] + ([closest] if closest else [])
        for group in (table, arm):                           # the closest one of each is enough
            if group:
                gap, b1, b2 = min(group)
                problems.append(f"collision/clearance: {b1} <-> {b2} gap {gap*1000:.1f} mm "
                                f"(< {clearance*1000:.0f} mm)")
        torque = np.abs(self.data.qfrc_bias[self.dofadr])   # qvel = 0 -> pure gravity
        frac = torque / self.force_limit
        for i in np.flatnonzero(frac > self.lim.max_torque_frac):
            problems.append(f"{ARM_JOINTS[i]} gravity torque {torque[i]:.2f} Nm is "
                            f"{frac[i]*100:.0f}% of servo limit")
        return problems

    # ---------- trajectory ----------
    def plan_trajectory(self, q0, q1):
        """Quintic (minimum-jerk) joint-space motion. Duration is chosen so that no
        joint exceeds max_vel or max_acc. Starts and ends at rest."""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        delta = np.abs(q1 - q0).max()
        # quintic peaks: v = 1.875 D/T, a = 5.7735 D/T^2
        T = max(1.875 * delta / self.lim.max_vel,
                np.sqrt(5.7735 * delta / self.lim.max_acc), self.lim.dt)
        t = np.arange(0, T + self.lim.dt / 2, self.lim.dt)
        t[-1] = T
        tau = t / T
        s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
        return t, q0 + s[:, None] * (q1 - q0)

    def check_trajectory(self, traj):
        for k, q in enumerate(traj):
            p = self.check_pose(q)
            if p:
                return [f"waypoint {k}/{len(traj)-1}: {msg}" for msg in p]
        return []

    # ---------- full pipeline ----------
    def plan_joints(self, q_goal, q_current, leaving_rest=False,
                    max_overshoot=np.radians(20), max_unsafe_frac=0.6):
        """Move to a given joint pose (e.g. READY), with the same safety checks.

        leaving_rest=True is for the first move out of the real arm's folded rest
        pose, which sits a few degrees past the model's limits and overlaps its
        coarse collision boxes. Then the start may violate joint limits (by at most
        max_overshoot) and self-clearance, but: no table contact at any point, the
        path must become fully safe within the first max_unsafe_frac of the move,
        and every waypoint after that must be safe."""
        q_goal, q_current = np.asarray(q_goal, float), np.asarray(q_current, float)
        goal_problems = self.check_pose(q_goal)
        if goal_problems:
            return Plan(False, problems=["goal pose unsafe: " + p for p in goal_problems])
        if not leaving_rest:
            start_problems = self.check_pose(q_current)
            if start_problems:
                return Plan(False, problems=["start pose unsafe: " + p for p in start_problems])
            t, traj = self.plan_trajectory(q_current, q_goal)
            problems = self.check_trajectory(traj)
            return Plan(not problems, q_goal if not problems else None, t, traj, problems=problems)

        over = np.maximum(self.lo - q_current, q_current - self.hi)
        if over.max() > max_overshoot:
            j = int(over.argmax())
            return Plan(False, problems=[f"start: {ARM_JOINTS[j]} is {np.degrees(over[j]):.1f} deg past "
                                         f"its limit (> {np.degrees(max_overshoot):.0f} allowed)"])
        t, traj = self.plan_trajectory(q_current, q_goal)
        first_safe = None
        for k, q in enumerate(traj):
            p = self.check_pose(q)
            if any("table" in m or "world" in m for m in p):
                return Plan(False, problems=[f"waypoint {k}: {m}" for m in p])
            if not p and first_safe is None:
                first_safe = k
            if p and first_safe is not None:
                return Plan(False, problems=[f"waypoint {k} unsafe after leaving rest: {m}" for m in p])
        if first_safe is None or first_safe > max_unsafe_frac * (len(traj) - 1):
            return Plan(False, problems=[f"path only becomes safe at waypoint {first_safe} of {len(traj)-1}"])
        return Plan(True, q_goal, t, traj)

    def plan(self, target, q_current, n_random_seeds=20, rng_seed=0, tol=5e-4):
        """IK from the current pose first; if that solution or the path to it is
        unsafe, retry from other seeds and keep the safe one needing least motion."""
        q_current = np.asarray(q_current, float)
        start_problems = self.check_pose(q_current)
        if start_problems:
            return Plan(False, problems=["start pose unsafe: " + p for p in start_problems])

        target = np.asarray(target, float)
        dist = np.linalg.norm(target - self.ws_center)
        if dist > self.ws_radius:
            return Plan(False, problems=[f"target is {dist*1000:.0f} mm from the shoulder, "
                                         f"max reach is ~{self.ws_radius*1000:.0f} mm"])
        if target[2] < self.lim.min_tip_z:
            return Plan(False, problems=[f"target z={target[2]*1000:.0f} mm is below the "
                                         f"{self.lim.min_tip_z*1000:.0f} mm table margin"])

        rng = np.random.default_rng(rng_seed)
        seeds = [q_current] + [rng.uniform(self.lo, self.hi) for _ in range(n_random_seeds)]
        best, problems = None, []
        for seed in seeds:
            res = self.ik(target, seed, tol=tol)
            if not res.success:
                problems.append(res.reason)
                continue
            p = self.check_pose(res.q)
            if not p:
                t, traj = self.plan_trajectory(q_current, res.q)
                p = self.check_trajectory(traj)
            if p:
                problems.extend(p)
                continue
            cost = np.abs(res.q - q_current).max()
            if best is None or cost < best[0]:
                best = (cost, res, t, traj)
            if seed is q_current:                 # the natural solution is fine, take it
                break
        if best is None:
            # de-duplicate, keep it readable
            uniq = list(dict.fromkeys(problems))[:5]
            return Plan(False, problems=["no safe solution found"] + uniq)
        _, res, t, traj = best
        return Plan(True, res.q, t, traj, res)

    # ---------- physics ----------
    def simulate(self, plan, q_start=None, viewer=None, realtime=False, settle=0.5):
        """Track plan.traj with the position actuators under full physics.
        Returns dict with max tracking error (rad), final tip error (m),
        peak actuator force fraction and whether any contact occurred."""
        import time
        m, d = self.model, self.data
        margins = m.geom_margin.copy()
        m.geom_margin[:] = 0                     # real contacts only during physics
        try:
            mocap = d.mocap_pos.copy()           # keep the target marker where it was
            mujoco.mj_resetData(m, d)
            d.mocap_pos[:] = mocap
            q0 = plan.traj[0] if q_start is None else q_start
            d.qpos[self.qadr] = q0
            d.ctrl[self.act] = q0
            mujoco.mj_forward(m, d)
            steps_per_wp = max(1, round(self.lim.dt / m.opt.timestep))
            n_settle = round(settle / self.lim.dt)
            refs = np.vstack([plan.traj, np.repeat(plan.traj[-1:], n_settle, axis=0)])
            max_err, max_force, touched = 0.0, 0.0, False
            prev = refs[0]
            for q_ref in refs:
                t0 = time.perf_counter()
                # Ramp the setpoint between waypoints at the physics rate. Holding
                # each 50 Hz waypoint as a step makes the (very stiff) servo model
                # saturate on every jump; the real servo also gets a smooth stream.
                for s in range(1, steps_per_wp + 1):
                    d.ctrl[self.act] = prev + (q_ref - prev) * s / steps_per_wp
                    mujoco.mj_step(m, d)
                    max_force = max(max_force, (np.abs(d.actuator_force[self.act]) / self.force_limit).max())
                prev = q_ref
                max_err = max(max_err, np.abs(d.qpos[self.qadr] - q_ref).max())
                touched |= d.ncon > 0
                if viewer is not None:
                    if not viewer.is_running():
                        break
                    viewer.sync()
                if realtime:
                    time.sleep(max(0.0, self.lim.dt - (time.perf_counter() - t0)))
            target_tip = self.fk_noreset(plan.traj[-1])
            tip_err = np.linalg.norm(d.site_xpos[self.ee] - target_tip)
        finally:
            m.geom_margin[:] = margins
        return dict(max_tracking_err_deg=np.degrees(max_err), final_tip_err_mm=tip_err * 1000,
                    peak_force_frac=max_force, contact=touched)

    def fk_noreset(self, q):
        """FK on a scratch MjData so it does not disturb a running simulation."""
        d = mujoco.MjData(self.model)
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, d)
        return d.site_xpos[self.ee].copy()
