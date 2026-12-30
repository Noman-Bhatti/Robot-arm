"""Safety tests for so101_ik: IK accuracy, singularity behaviour, collision and
limit checks, trajectory velocity/acceleration limits, and the physics run."""
import mujoco
import numpy as np
import pytest

from so101_ik import N, REST, SO101


@pytest.fixture(scope="module")
def arm():
    return SO101()


def _safe_random_poses(arm, n, seed=1):
    rng = np.random.default_rng(seed)
    poses = []
    while len(poses) < n:
        q = rng.uniform(arm.lo, arm.hi)
        if not arm.check_pose(q):
            poses.append(q)
    return poses


def test_rest_pose_is_safe_and_not_zero(arm):
    assert arm.check_pose(REST) == []
    assert np.abs(REST).max() > np.radians(45)      # zero = fully stretched, never "home"


def test_ik_round_trip(arm):
    """Targets made by FK of safe poses must be solved to within tolerance."""
    fails = 0
    for q_true in _safe_random_poses(arm, 20):
        target = arm.fk(q_true)
        res = arm.ik(target, REST)
        if not res.success:
            res = arm.ik(target, q_true + np.radians(10))   # nearby seed
        fails += not res.success
        if res.success:
            assert np.linalg.norm(arm.fk(res.q) - target) < 5e-4
    assert fails == 0


def test_ik_unreachable_fails_cleanly(arm):
    """Beyond full stretch (singular): DLS must report failure, stay in limits,
    and never take a joint step larger than max_step."""
    q_prev = REST.copy()
    res = arm.ik([0.6, 0.0, 0.25], REST)
    assert not res.success and "did not converge" in res.reason
    assert np.all(res.q >= arm.lo - 1e-9) and np.all(res.q <= arm.hi + 1e-9)
    assert np.all(np.isfinite(res.q))
    # step bound: re-run iteration by iteration
    q = q_prev
    for _ in range(50):
        q_next = arm.ik([0.6, 0.0, 0.25], q, max_iter=1).q
        assert np.abs(q_next - q).max() <= np.radians(5) + 1e-9
        q = q_next


def test_check_pose_flags_joint_limit(arm):
    q = REST.copy()
    q[2] = arm.hi[2] + np.radians(1)
    assert any("outside" in p for p in arm.check_pose(q))


def test_check_pose_flags_table(arm):
    # shoulder pitched down hard with a straight arm puts the tip through the table
    q = np.radians([0, 60, 0, 0, 0])
    problems = arm.check_pose(q)
    assert any("table" in p or "world" in p for p in problems)


def test_check_pose_flags_self_collision(arm):
    # folded with the wrist curled back into the shoulder, tip still above the table,
    # so this is a pure self-collision
    problems = arm.check_pose(np.radians([0, -85, 70, 90, 0]))
    assert problems and all("world" not in p and "table" not in p for p in problems)
    assert any("shoulder" in p and "gripper" in p for p in problems)


def test_close_parts_missed_by_contacts_are_flagged(arm):
    """Poses where MuJoCo reports no contact although two parts are inside the clearance."""
    rng = np.random.default_rng(0)
    missed = 0
    for q in rng.uniform(arm.lo, arm.hi, size=(1000, N)):
        arm._set(q)
        if arm.data.ncon == 0 and arm.closest_parts(arm.lim.clearance):
            missed += 1
            assert any("collision" in p for p in arm.check_pose(q))
    assert missed > 0                                # otherwise this test checks nothing


def test_check_pose_flags_the_base(arm):
    """The base has no collision shape in the model, but hitting it must be noticed."""
    rng = np.random.default_rng(0)
    hits = 0
    for q in rng.uniform(arm.lo, arm.hi, size=(1000, N)):
        hits += any("base <->" in p or "<-> base" in p for p in arm.check_pose(q))
    assert hits > 0


def test_upper_arm_never_gets_near_the_base(arm):
    """Why closest_parts() may skip that pair. Only two joints move the upper arm."""
    m = arm.model
    shapes = {b: [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(b).id
                  and (b == "base" or m.geom_contype[g])] for b in ("base", "upper_arm")}
    for pan in np.linspace(arm.lo[0], arm.hi[0], 9):
        for lift in np.linspace(arm.lo[1], arm.hi[1], 9):
            arm._set([pan, lift, 0, 0, 0])
            gap = min(mujoco.mj_geomDistance(m, arm.data, a, b, 0.1, None)
                      for a in shapes["base"] for b in shapes["upper_arm"])
            assert gap > 2 * arm.lim.clearance - 0.001


def test_trajectory_respects_limits(arm):
    q0, q1 = REST, np.radians([60, -30, 40, 10, 90])
    t, traj = arm.plan_trajectory(q0, q1)
    assert np.allclose(traj[0], q0) and np.allclose(traj[-1], q1)
    vel = np.diff(traj, axis=0) / np.diff(t)[:, None]
    acc = np.diff(vel, axis=0) / np.diff(t)[1:, None]
    assert np.abs(vel).max() <= arm.lim.max_vel * 1.01
    assert np.abs(acc).max() <= arm.lim.max_acc * 1.05     # finite-difference slack
    assert np.abs(vel[0]).max() < 0.05 * arm.lim.max_vel and np.abs(vel[-1]).max() < 0.05 * arm.lim.max_vel


@pytest.mark.parametrize("target, why", [
    ([0.60, 0.00, 0.10], "reach"),
    ([0.25, 0.10, -0.02], "table"),
])
def test_plan_rejects_unsafe_targets(arm, target, why):
    plan = arm.plan(target, REST)
    assert not plan.ok and any(why in p for p in plan.problems)


def test_plan_rejects_unsafe_start(arm):
    plan = arm.plan([0.25, 0.10, 0.15], np.radians([0, 60, 0, 0, 0]))
    assert not plan.ok and "start pose unsafe" in plan.problems[0]


@pytest.mark.parametrize("target", [[0.25, 0.10, 0.15], [0.20, -0.15, 0.05], [0.30, 0.00, 0.30]])
def test_plan_and_physics(arm, target):
    plan = arm.plan(target, REST)
    assert plan.ok, plan.problems
    assert arm.check_trajectory(plan.traj) == []
    assert np.linalg.norm(arm.fk(plan.q_goal) - target) < 5e-4
    report = arm.simulate(plan, q_start=REST)
    assert not report["contact"]
    assert report["max_tracking_err_deg"] < 0.5
    assert report["peak_force_frac"] < 0.8
    assert report["final_tip_err_mm"] < 1.0
    assert plan.traj.shape[1] == N
