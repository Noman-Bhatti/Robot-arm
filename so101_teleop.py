"""Reverse mirror test: drag the sphere in MuJoCo, the REAL arm follows (sim -> real).

Unlike the mirror test (torque off, you move the arm), here torque is ON: the motors
move the arm. Torque goes on without a jump (hold_here) and off again at the end.

Each time the sphere moves, so101_ik.plan() solves IK from the current pose and checks
the goal and the straight joint path to it (limits, clearance, table, torque). The
command then steps towards that goal at <= --speed deg/s, every step is checked again,
and is sent to the real arm. Position only: the solver picks the wrist pitch.

In the viewer: double-click the sphere, then Ctrl + right-drag it (Shift = horizontal).
Green = the arm is going there. Red = rejected: the arm stays at the last good target.

    python so101_teleop.py              sim only, arm untouched
    python so101_teleop.py --execute    real arm follows (asks to confirm)

Real arm: rest -> READY -> follow the sphere -> (close viewer) -> READY -> rest -> torque off.
Ctrl+C or any error: the arm stops and holds, then you support it and release.
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from so101_ik import READY, SO101, Limits, Plan

GREEN = [0.1, 0.9, 0.1, 0.8]
RED = [1.0, 0.1, 0.1, 0.8]


def teleop(arm, viewer, q, real=None):
    """Follow the sphere until the viewer is closed. Returns the last commanded pose."""
    marker = arm.model.geom("target_marker").id
    max_step = arm.lim.max_vel * arm.lim.dt                  # biggest joint change per tick
    q_goal, last_target, ok = q.copy(), None, True
    with viewer.lock():
        arm.data.mocap_pos[0] = arm.fk(q)                    # sphere starts at the gripper
        arm._set(q)

    while viewer.is_running():
        t0 = time.perf_counter()
        viewer.sync()
        with viewer.lock():
            mujoco.mjv_applyPerturbPose(arm.model, arm.data, viewer.perturb, 1)   # mouse drag
            target = arm.data.mocap_pos[0].copy()
            if last_target is None or np.linalg.norm(target - last_target) > 1e-4:
                last_target = target
                # no random seeds: only solutions reachable smoothly from where the arm is.
                # 2 mm tolerance: finer than the servos can position the tip anyway
                plan = arm.plan(target, q, n_random_seeds=0, tol=2e-3)
                if plan.ok:
                    q_goal = plan.q_goal
                elif ok:
                    print("rejected:", plan.problems[-1])
                ok = plan.ok
                arm.model.geom_rgba[marker] = GREEN if ok else RED

            d = q_goal - q
            q_next = q + d * min(1.0, max_step / max(np.abs(d).max(), 1e-9))
            if arm.check_pose(q_next):                       # never send an unchecked pose
                q_goal = q                                   # hold
            else:
                q = q_next
            if real is not None:
                real.command_q(q)
            arm._set(q)
        time.sleep(max(0.0, arm.lim.dt - (time.perf_counter() - t0)))
    return q


def run_real(arm, speed, port):
    try:
        from so101_real import RealSO101, SafetyStop
    except ImportError:
        print("lerobot is not installed here: run --execute on the machine the arm is plugged into")
        return
    from so101_execute import run_move
    from so101_ik import ARM_JOINTS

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
        home = Plan(True, q_rest, leave.times, leave.traj[::-1].copy())

        print(f"\nREAL ARM WILL MOVE (torque on) to READY, then follow the sphere at <= {speed:.0f} deg/s.")
        print("Clear the area, keep a hand near the power switch. Close the viewer to finish.")
        if input("Type 'go' to start (anything else cancels): ").strip().lower() != "go":
            print("cancelled, arm untouched")
            return
        try:
            real.hold_here()                                 # torque on, goal = present: no jump
            time.sleep(0.5)
            jump = np.degrees(np.abs(real.read_q() - q_rest)).max()
            if jump > 3:
                raise SafetyStop(f"arm moved {jump:.1f} deg on torque-on")
            run_move(arm, real, "rest -> READY", leave)

            with mujoco.viewer.launch_passive(arm.model, arm.data) as viewer:
                q_end = teleop(arm, viewer, READY.copy(), real)

            back = arm.plan_joints(READY, q_end)
            if not back.ok:
                raise SafetyStop("can't plan back to READY: " + "; ".join(back.problems))
            run_move(arm, real, "-> READY", back)
            run_move(arm, real, "READY -> rest", home)
            err = np.degrees(np.abs(real.read_q() - q_rest)).max()
            if err > 5:
                raise SafetyStop(f"back at rest but {err:.1f} deg off: not releasing automatically")
            real.release()
            print("back at rest, torque off")
        except (SafetyStop, KeyboardInterrupt, Exception) as e:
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
    ap.add_argument("--execute", action="store_true", help="the real arm follows the sphere")
    ap.add_argument("--speed", type=float, default=20.0, help="max joint speed, deg/s (default 20)")
    ap.add_argument("--port", help="arm serial port (default: COM3 on Windows, /dev/ttyACM0 on Linux)")
    args = ap.parse_args()
    arm = SO101(limits=Limits(max_vel=np.radians(args.speed), max_acc=np.radians(2 * args.speed)))
    if args.execute:
        run_real(arm, args.speed, args.port)
    else:
        print("sim only (add --execute for the real arm). Double-click the sphere, Ctrl+right-drag it.")
        with mujoco.viewer.launch_passive(arm.model, arm.data) as viewer:
            teleop(arm, viewer, READY.copy())


if __name__ == "__main__":
    main()
