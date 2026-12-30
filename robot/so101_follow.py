"""Milestones 4-5: the SIM arm follows your wrist, position and rotation. No real arm here.

    python robot/so101_follow.py                      live: then start the tracker, or play a recording
    python robot/so101_follow.py --speed 60           faster arm (max joint speed, deg/s)
    python robot/so101_follow.py --report camera/recordings/20261226-180947.csv
                                                      no window: how well does it follow a recording?

Every 20 ms the arm takes one small step towards the sphere. If it can't reach the sphere it
goes as close as it can. Every step goes through SO101.check_pose() first: an unsafe step is
never taken, the arm waits instead.
"""
import argparse
import csv
import time

import mujoco
import mujoco.viewer
import numpy as np

from so101_ik import N, READY, SO101, Limits, Plan
from so101_wrist import CENTER, GRAY, GREEN, WristMap, WristReceiver, draw_extras

ROLL = N - 1                     # wrist_roll is the last arm joint: it follows your palm directly
# The arm shape it starts from and prefers: gripper level, tilted a little down. With the
# gripper tilted up instead, the arm folds up and gets stuck on low, close targets.
SHAPE = np.radians([0.0, -40.0, 38.0, 18.0, 0.0])
SPEED = 20.0                     # deg/s, same default as the real arm in so101_teleop.py


class Follower:
    """self.q is the commanded pose: always safe, and never faster than arm.lim.max_vel."""

    def __init__(self, arm):
        self.arm = arm
        self.home = arm.ik(CENTER, SHAPE, tol=2e-3).q
        start = arm.plan_joints(self.home, READY)    # is there a safe way there?
        if not start.ok:
            raise RuntimeError("can't get to the middle of the safe zone: " + "; ".join(start.problems))
        self.q = self.home.copy()
        self.blocked = False

    def solve(self, target, roll, steps=8, damping=0.02, k_home=0.05):
        """Joint pose with the tip at (or as near as possible to) target, starting from self.q.
        The first four joints place the tip, the last one is the wrist rotation."""
        arm, q = self.arm, self.q.copy()
        q[ROLL] = np.clip(self.home[ROLL] + np.radians(roll), arm.lo[ROLL], arm.hi[ROLL])
        for _ in range(steps):
            error = target - arm.fk(q)
            if np.linalg.norm(error) < 1e-3:
                break
            J = arm.jacobian(q)[:, :ROLL]
            J_inv = J.T @ np.linalg.inv(J @ J.T + damping ** 2 * np.eye(3))
            dq = J_inv @ error
            dq += (np.eye(ROLL) - J_inv @ J) @ (k_home * (self.home - q)[:ROLL])
            dq *= min(1.0, np.radians(10) / max(np.abs(dq).max(), 1e-9))
            q[:ROLL] = np.clip(q[:ROLL] + dq, arm.lo[:ROLL], arm.hi[:ROLL])
        return q

    def step(self, target, roll):
        """Move one tick towards the target. Returns the new pose."""
        max_step = self.arm.lim.max_vel * self.arm.lim.dt
        d = self.solve(target, roll) - self.q
        d[:ROLL] *= min(1.0, max_step / max(np.abs(d[:ROLL]).max(), 1e-9))     # keep the direction
        d[ROLL] = np.clip(d[ROLL], -max_step, max_step)
        no_roll = np.append(d[:ROLL], 0.0)
        self.blocked = False
        for option in (d, no_roll, d / 4):
            if not self.arm.check_pose(self.q + option):
                self.q = self.q + option
                return self.q
        self.blocked = True                          # every option is unsafe: wait here
        return self.q


def make_arm(speed):
    return SO101(limits=Limits(max_vel=np.radians(speed), max_acc=np.radians(2 * speed)))


def follow_recording(arm, path, mirror=False):
    """Play a recording through the whole chain, 20 ms at a time, without waiting.
    Returns times, sphere positions, poses, blocked flags and computing time per step (ms)."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    row_t = np.array([float(r["t"]) for r in rows])
    row_t -= row_t[0]
    wrist, follower = WristMap(), Follower(arm)
    times = np.arange(0, row_t[-1], arm.lim.dt)
    targets, poses, blocked, ms, k = [], [], [], [], 0
    for t in times:
        while k < len(rows) and row_t[k] <= t:
            r = rows[k]
            move = [float(r["smooth_" + n] or "nan") for n in ("right", "up", "forward")]
            wrist.update(move, float(r["smooth_roll"] or "nan"), r["tracked"] == "1", mirror)
            k += 1
        t0 = time.perf_counter()
        poses.append(follower.step(wrist.target, wrist.roll))
        ms.append(1000 * (time.perf_counter() - t0))
        targets.append(wrist.target)
        blocked.append(follower.blocked)
    return times, np.array(targets), np.array(poses), np.array(blocked), np.array(ms)


def report(path, speeds, mirror):
    print(f"{'speed':>9s}{'typical gap':>13s}{'worst 10%':>11s}{'delay':>9s}{'waiting':>9s}"
          f"{'unsafe':>8s}{'step time':>11s}{'servo error':>13s}{'contact':>9s}")
    for speed in speeds:
        arm = make_arm(speed)
        times, targets, poses, blocked, ms = follow_recording(arm, path, mirror)
        unsafe = sum(bool(arm.check_pose(q)) for q in poses)
        tips = np.array([arm.fk(q) for q in poses])
        gap = 100 * np.linalg.norm(tips - targets, axis=1)
        # delay = the time shift that makes the arm's path match the sphere's best
        shifts = range(0, min(150, len(tips) - 1))
        miss = [np.linalg.norm(tips[s:] - targets[:len(targets) - s], axis=1).mean() for s in shifts]
        physics = arm.simulate(Plan(True, poses[-1], times, poses))
        print(f"{speed:5.0f} d/s{np.median(gap):10.1f} cm{np.percentile(gap, 90):8.1f} cm"
              f"{int(np.argmin(miss)) * arm.lim.dt:7.2f} s{100 * blocked.mean():8.1f}%{unsafe:8d}"
              f"{np.percentile(ms, 99):8.1f} ms{physics['max_tracking_err_deg']:9.2f} deg"
              f"{'YES' if physics['contact'] else 'no':>9s}", flush=True)
    print("gap = gripper to sphere, step time = slowest 1% (must stay under 20 ms)")


def live(speed):
    arm = make_arm(speed)
    marker = arm.model.geom("target_marker").id
    follower, wrist, link = Follower(arm), WristMap(), WristReceiver()
    following, last_print = False, 0.0
    print(f"SIM only, up to {speed:.0f} deg/s. Waiting for the tracker or a recording. Close the viewer to stop.")
    try:
        with mujoco.viewer.launch_passive(arm.model, arm.data) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = [0.15, 0, 0.15]
                viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 180, -30, 1.0
            while viewer.is_running():
                t0 = time.perf_counter()
                message = link.newest()
                if message is not None:
                    following = message["tracked"] and message["follow"]
                    wrist.update(message["move"], message["roll"], following, message["mirror"])
                elif link.silent() and following:
                    following = False
                    wrist.update(None, None, False)
                with viewer.lock():                  # the solver uses the same data the viewer draws
                    q = follower.step(wrist.target, wrist.roll)
                    arm.data.mocap_pos[0] = wrist.target
                    arm.model.geom_rgba[marker] = GREEN if following else GRAY
                    arm._set(q)
                    gap = 100 * np.linalg.norm(arm.data.site_xpos[arm.ee] - wrist.target)
                    draw_extras(viewer.user_scn, [])
                viewer.sync()
                if t0 - last_print > 0.25:
                    print(f"{'following' if following else 'holding  '}  gap to sphere {gap:5.1f} cm"
                          f"   rotation {wrist.roll:+5.0f} deg  {'WAITING: unsafe' if follower.blocked else '':16s}",
                          end="\r", flush=True)
                    last_print = t0
                time.sleep(max(0.0, arm.lim.dt - (time.perf_counter() - t0)))
    finally:
        link.close()
    print("\nviewer closed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, help=f"max joint speed, deg/s (default {SPEED:.0f})")
    ap.add_argument("--report", metavar="CSV", help="measure how well a recording is followed, no window")
    ap.add_argument("--mirror", action="store_true", help="mirror mode for --report")
    args = ap.parse_args()
    if args.report:
        report(args.report, [args.speed] if args.speed else [20, 40, 60, 90], args.mirror)
    else:
        live(args.speed or SPEED)


if __name__ == "__main__":
    main()
