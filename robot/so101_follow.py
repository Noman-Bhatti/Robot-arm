"""Milestones 4-6: the arm follows your wrist. SIM only, unless you add --execute.

    python robot/so101_follow.py                      sim: then start the tracker, or play a recording
    python robot/so101_follow.py --speed 60           faster arm (max joint speed, deg/s)
    python robot/so101_follow.py --no-roll            without wrist rotation
    python robot/so101_follow.py --flat               only left/right and up/down (also without rotation)
    python robot/so101_follow.py --execute            THE REAL ARM MOVES too (asks first, always --no-roll)
    python robot/so101_follow.py --report camera/recordings/20261226-180947.csv
                                                      no window: how well does it follow a recording?

Every 20 ms the arm takes one small step towards the sphere. If it can't reach the sphere it
goes as close as it can. Every step goes through SO101.check_pose() first: an unsafe step is
never taken, the arm waits instead. Release space, or lose the hand, and it stops right there.

Real arm: rest -> READY -> middle of the zone -> follow -> (close the viewer) -> middle ->
READY -> rest -> torque off. The viewer is a separate process: if it is closed, crashes or
freezes, the arm still goes home. Ctrl+C or any error: the arm stops and holds, then you
support it and release. The gripper is never powered.
"""
import argparse
import csv
import multiprocessing as mp
import time

import mujoco
import mujoco.viewer
import numpy as np

from so101_ik import ARM_JOINTS, N, READY, SO101, Limits, Plan
from so101_wrist import CENTER, GRAY, GREEN, SHOULDER, WristMap, WristReceiver, clamp, draw_extras

ROLL = N - 1                     # wrist_roll is the last arm joint: it follows your palm directly
# The arm shape it starts from and prefers: gripper level, tilted a little down. With the
# gripper tilted up instead, the arm folds up and gets stuck on low, close targets.
SHAPE = np.radians([0.0, -40.0, 38.0, 18.0, 0.0])
MAX_REAL_SPEED = 40.0            # deg/s, --execute refuses more than this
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


def advance(follower, wrist, following):
    """One tick: a step towards the sphere, or stand still and bring the sphere back to the
    gripper, so the arm neither keeps going after a release nor jumps when you start again."""
    if following:
        return follower.step(wrist.target, wrist.roll)
    wrist.target = clamp(follower.arm.fk(follower.q))
    wrist.roll = float(np.degrees(follower.q[ROLL] - follower.home[ROLL]))
    return follower.q


def lock(move, roll, flat, no_roll):
    """Leave out forward/back (flat) and wrist rotation (flat or no_roll)."""
    right, up, forward = move
    return [right, up, 0.0 if flat else forward], float("nan") if flat or no_roll else roll


class SagLog:
    """How far the real joints stay from their command while the arm stands still. That is
    sag: the motors don't push hard enough to carry the arm's weight all the way."""

    def __init__(self, arm):
        self.arm, self.command, self.still, self.rows = arm, None, 0, []

    def add(self, command, present):
        """command = the pose sent now, present = where the arm was just before that."""
        if self.command is not None:
            self.still = self.still + 1 if np.array_equal(command, self.command) else 0
            if self.still * self.arm.lim.dt > 0.5:   # settled: no lag from moving left
                tip = self.arm.fk(command)
                reach = np.linalg.norm(tip[:2] - SHOULDER)
                self.rows.append([reach, tip[2], *np.degrees(self.command - present)])
        self.command = np.array(command)

    def report(self):
        if not self.rows:
            print("no sag measured: the arm never stood still for half a second")
            return
        rows = np.array(self.rows)
        print("sag while standing still, command minus real angle (deg):")
        print(f"{'reach':>9s}{'height':>9s}" + "".join(f"{j:>15s}" for j in ARM_JOINTS))
        spot = np.round(rows[:, :2] / 0.05).astype(int)          # group by 5 cm
        for s in np.unique(spot, axis=0):
            r = np.median(rows[(spot == s).all(axis=1)], axis=0)
            print(f"{100*r[0]:6.0f} cm{100*r[1]:6.0f} cm" + "".join(f"{x:+15.1f}" for x in r[2:]))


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
    targets, poses, blocked, ms, k, following = [], [], [], [], 0, False
    for t in times:
        while k < len(rows) and row_t[k] <= t:
            r = rows[k]
            move = [float(r["smooth_" + n] or "nan") for n in ("right", "up", "forward")]
            following = r["tracked"] == "1"
            wrist.update(move, float(r["smooth_roll"] or "nan"), following, mirror)
            k += 1
        t0 = time.perf_counter()
        poses.append(advance(follower, wrist, following))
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


def viewer_process(to_viewer, beat):
    """The window, in its own process: the arm's safety never depends on it. Shared memory,
    so neither side can block the other. to_viewer = [pose (5), sphere (3), following]."""
    try:
        arm = SO101()
        marker = arm.model.geom("target_marker").id
        with mujoco.viewer.launch_passive(arm.model, arm.data) as viewer:
            with viewer.lock():
                viewer.cam.lookat[:] = [0.15, 0, 0.15]
                viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 180, -30, 1.0
            while viewer.is_running():
                state = np.array(to_viewer[:])
                with viewer.lock():
                    arm.data.mocap_pos[0] = state[N:N + 3]
                    arm.model.geom_rgba[marker] = GREEN if state[-1] else GRAY
                    arm._set(state[:N])
                    draw_extras(viewer.user_scn, [])
                viewer.sync()
                beat.value += 1
                time.sleep(arm.lim.dt)
    except KeyboardInterrupt:
        pass


def follow(follower, link, proc, to_viewer, beat, flat, no_roll, real=None, sag=None):
    """Follow the wrist until the viewer is gone: closed, crashed, or frozen for 1 s."""
    arm, wrist, following, last_print = follower.arm, WristMap(), False, 0.0
    follower_command = None                          # the last pose sent to the real arm
    to_viewer[:] = [*follower.q, *CENTER, 0.0]
    t_start = time.perf_counter()
    while beat.value == 0:                           # the window takes a few seconds to open
        if not proc.is_alive() or time.perf_counter() - t_start > 60:
            print("viewer did not start")
            return
        time.sleep(0.05)
    print("following. Hold space in the tracker window. Close the viewer to finish.")
    last_beat, last_heard = 0, time.perf_counter()
    while True:
        t0 = time.perf_counter()
        if beat.value != last_beat:
            last_beat, last_heard = beat.value, t0
        if not proc.is_alive() or t0 - last_heard > 1.0:
            print("\nviewer closed" if not proc.is_alive() else "\nviewer stopped responding")
            return
        message = link.newest()
        if message is not None:
            move, roll = lock(message["move"], message["roll"], flat, no_roll)
            following = bool(message["tracked"] and message["follow"] and np.isfinite(move).all())
            wrist.update(move, roll, following, message["mirror"])
        elif link.silent() and following:
            following = False
            wrist.update(None, None, False)
        q = advance(follower, wrist, following)
        behind = ""
        if real is not None:
            before = follower_command if follower_command is not None else q
            present = real.command_q(q)
            follower_command = q.copy()
            error = np.degrees(np.abs(before - present))
            behind = f"  furthest behind: {ARM_JOINTS[int(error.argmax())]} {error.max():.1f} deg   "
            if sag is not None:
                sag.add(q, present)
        to_viewer[:] = [*q, *wrist.target, float(following)]
        if t0 - last_print > 0.25:
            gap = 100 * np.linalg.norm(arm.fk(q) - wrist.target)
            print(f"{'following' if following else 'holding  '}  gap to sphere {gap:5.1f} cm"
                  f"   rotation {wrist.roll:+5.0f} deg  {'WAITING: unsafe' if follower.blocked else '':16s}{behind}",
                  end="\r", flush=True)
            last_print = t0
        time.sleep(max(0.0, arm.lim.dt - (time.perf_counter() - t0)))


def run_follow(follower, flat, no_roll, real=None, sag=None):
    """Open the viewer, follow, and make sure the viewer is gone afterwards."""
    link = WristReceiver()
    to_viewer, beat = mp.Array("d", N + 4), mp.Value("L", 0)
    proc = mp.Process(target=viewer_process, args=(to_viewer, beat), daemon=True)
    proc.start()
    try:
        follow(follower, link, proc, to_viewer, beat, flat, no_roll, real, sag)
    finally:
        link.close()
        proc.join(timeout=2)
        if proc.is_alive():
            proc.terminate()


def back_to_middle(follower, real, timeout=20.0):
    """Drive the arm from anywhere in the zone to its middle, with the same checked steps."""
    dt = follower.arm.lim.dt
    for _ in range(int(timeout / dt)):
        t0 = time.perf_counter()
        q = follower.step(CENTER, 0.0)
        real.command_q(q)
        if np.linalg.norm(follower.arm.fk(q) - CENTER) < 0.005 and abs(q[ROLL] - follower.home[ROLL]) < 0.02:
            return
        time.sleep(max(0.0, dt - (time.perf_counter() - t0)))
    raise RuntimeError("could not get back to the middle of the zone")


def real_session(follower, real, q_rest, leave, do_follow):
    """The whole real-arm run. Any problem raises, and run_real() then stops and holds."""
    from so101_execute import run_move
    arm = follower.arm

    def move_to(name, q_goal, q_from):
        plan = arm.plan_joints(q_goal, q_from)
        if not plan.ok:
            raise RuntimeError(f"no safe way {name}: " + "; ".join(plan.problems))
        run_move(arm, real, name, plan)

    real.hold_here()                                 # torque on, goal = present: no jump
    time.sleep(0.5)
    jump = np.degrees(np.abs(real.read_q() - q_rest)).max()
    if jump > 3:
        raise RuntimeError(f"arm moved {jump:.1f} deg on torque-on")
    run_move(arm, real, "rest -> READY", leave)
    move_to("READY -> middle", follower.home, READY)

    do_follow()

    back_to_middle(follower, real)
    move_to("middle -> READY", READY, follower.q)
    run_move(arm, real, "READY -> rest", Plan(True, q_rest, leave.times, leave.traj[::-1].copy()))
    err = np.degrees(np.abs(real.read_q() - q_rest)).max()
    if err > 5:
        raise RuntimeError(f"back at rest but {err:.1f} deg off: not releasing automatically")
    real.release()
    print("back at rest, torque off")


def run_real(speed, port, flat):
    try:
        from so101_real import RealSO101
    except ImportError:
        print("lerobot is not installed here: run --execute on the machine the arm is plugged into")
        return
    arm = make_arm(speed)
    follower = Follower(arm)
    with RealSO101(port=port) as real:
        torque = real.torque_enabled()
        if any(torque[j] for j in ARM_JOINTS):
            print("arm motors already have torque on:", torque, "\nrefusing: start from a released arm at rest")
            return
        q_rest = real.read_q()
        print("real arm at (deg):", np.round(np.degrees(q_rest), 1))
        leave = arm.plan_joints(READY, q_rest, leaving_rest=True)
        if not leave.ok:
            print("PLAN REJECTED (rest -> READY):", *leave.problems, sep="\n  - ")
            return
        print(f"\nREAL ARM WILL MOVE (torque on) to the middle of the zone, then follow your hand at <= {speed:.0f} deg/s.")
        print("Left/right and up/down only." if flat else "In all directions, including towards you when you reach for the camera.")
        print("Clear the area, keep a hand near the power switch.")
        if input("Type 'go' to start (anything else cancels): ").strip().lower() != "go":
            print("cancelled, arm untouched")
            return
        sag = SagLog(arm)
        try:
            real_session(follower, real, q_rest, leave, lambda: run_follow(follower, flat, True, real, sag))
            sag.report()
        except (KeyboardInterrupt, Exception) as e:
            try:
                real.stop_and_hold()
            finally:
                print(f"\nSTOPPED: {type(e).__name__}: {e}")
                print("Arm is HOLDING its position (torque on).")
                input("Support the arm with your hand, then press Enter to release torque...")
                real.release()
                print("torque off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, help=f"max joint speed, deg/s (default {SPEED:.0f})")
    ap.add_argument("--report", metavar="CSV", help="measure how well a recording is followed, no window")
    ap.add_argument("--mirror", action="store_true", help="mirror mode for --report")
    ap.add_argument("--flat", action="store_true", help="only left/right and up/down, no wrist rotation")
    ap.add_argument("--no-roll", action="store_true", help="without wrist rotation")
    ap.add_argument("--execute", action="store_true", help="the REAL arm follows (always --no-roll for now)")
    ap.add_argument("--port", help="arm serial port (default: COM3 on Windows, /dev/ttyACM0 on Linux)")
    args = ap.parse_args()
    speed = args.speed or SPEED
    if args.execute and (args.report or speed > MAX_REAL_SPEED):
        ap.error(f"--execute can't be used with --report or above {MAX_REAL_SPEED:.0f} deg/s")
    if args.report:
        report(args.report, [args.speed] if args.speed else [20, 40, 60, 90], args.mirror)
    elif args.execute:
        run_real(speed, args.port, args.flat)
    else:
        print(f"SIM only, up to {speed:.0f} deg/s. Opening the viewer...")
        run_follow(Follower(make_arm(speed)), args.flat, args.no_roll)


if __name__ == "__main__":
    main()
