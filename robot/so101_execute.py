"""Plan in MuJoCo, then (optionally) run it on the REAL SO-101.

Sequence:  real rest pose -> READY -> [target -> READY] -> back to the rest pose -> torque off

    python robot/so101_execute.py                              dry run: plan + preview in viewer, arm untouched
    python robot/so101_execute.py --target 0.25 0.10 0.15      dry run including an IK target
    python robot/so101_execute.py --target 0.25 0.10 0.15 --execute     actually move (asks to confirm)

Safety:
  * every move is planned and checked by so101_ik (limits, clearance, table, torque)
  * slow by default (15 deg/s); the arm's start pose is read from the arm, not assumed
  * torque is enabled only after the goal is set to the present position (no jump)
  * every 20 ms command is checked against where the arm really is; if a joint lags
    by more than 8 deg (blocked, hit something) the arm stops and holds
  * Ctrl+C at any time: the arm stops and holds; you then release it by hand
  * gripper is never powered
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from so101_ik import ARM_JOINTS, READY, SO101, Limits, Plan
from so101_real import RealSO101, SafetyStop


def build_moves(arm, q_rest, target):
    moves = []
    leave = arm.plan_joints(READY, q_rest, leaving_rest=True)
    if not leave.ok:
        return None, ["leaving rest: " + p for p in leave.problems]
    moves.append(("rest -> READY", leave))
    if target is not None:
        go = arm.plan(target, READY)
        if not go.ok:
            return None, [f"READY -> {target}: " + p for p in go.problems]
        back = arm.plan_joints(READY, go.q_goal)
        if not back.ok:
            return None, ["target -> READY: " + p for p in back.problems]
        moves += [(f"READY -> {target}", go), ("target -> READY", back)]
    # home = the leave-rest move played backwards: same checked path, ends exactly at rest
    home = Plan(True, q_rest, leave.times, leave.traj[::-1].copy())
    moves.append(("READY -> rest", home))
    return moves, []


def preview(arm, moves, viewer, dt):
    for _, plan in moves:
        for q in plan.traj:
            if not viewer.is_running():
                return
            arm._set(q)
            viewer.sync()
            time.sleep(dt)
        time.sleep(0.5)


def run_move(arm, real, name, plan, viewer=None):
    """Stream one checked plan to the real arm at plan rate, then let it settle."""
    dt = arm.lim.dt
    print(f"  {name}  ({plan.times[-1]:.1f} s)")
    t_start = time.perf_counter()
    for k, q in enumerate(plan.traj):
        q_now = real.command_q(q)
        if viewer is not None and viewer.is_running():
            arm._set(q_now)                        # viewer shows the REAL arm
            viewer.sync()
        sleep = t_start + (k + 1) * dt - time.perf_counter()
        if sleep > 0:
            time.sleep(sleep)
    time.sleep(0.7)                                # settle
    err = np.degrees(np.abs(real.read_q() - plan.traj[-1]))
    print(f"     settled, joint error (deg): {np.round(err, 1)}")


def execute(arm, real, moves, viewer, q_rest):
    real.hold_here()
    time.sleep(0.5)
    jump = np.degrees(np.abs(real.read_q() - q_rest)).max()
    if jump > 3:
        raise SafetyStop(f"arm moved {jump:.1f} deg on torque-on")
    print("torque on, holding at rest")

    for name, plan in moves:
        run_move(arm, real, name, plan, viewer)
        if plan.ik is not None:                    # the IK move: compare with the target
            tip = arm.fk(real.read_q())
            print(f"     tip by FK of measured joints: {np.round(tip, 3)} m")
        time.sleep(1.0)

    err = np.degrees(np.abs(real.read_q() - q_rest)).max()
    if err > 5:
        raise SafetyStop(f"back at rest but {err:.1f} deg off: not releasing automatically")
    real.release()
    print("back at rest, torque off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=float, nargs=3, metavar=("X", "Y", "Z"))
    ap.add_argument("--execute", action="store_true", help="actually move the real arm")
    ap.add_argument("--speed", type=float, default=15.0, help="max joint speed, deg/s (default 15)")
    args = ap.parse_args()

    arm = SO101(limits=Limits(max_vel=np.radians(args.speed), max_acc=np.radians(2 * args.speed)))
    with RealSO101() as real:
        torque = real.torque_enabled()
        if any(torque[j] for j in ARM_JOINTS):
            print("arm motors already have torque on:", torque, "\nrefusing: start from a released arm at rest")
            return
        q_rest = real.read_q()
        print("real arm at (deg):", np.round(np.degrees(q_rest), 1))

        moves, problems = build_moves(arm, q_rest, args.target)
        if problems:
            print("PLAN REJECTED:")
            for p in problems:
                print("  -", p)
            return
        total = sum(p.times[-1] for _, p in moves)
        print(f"plan OK: {len(moves)} moves, {total:.1f} s of motion at <= {args.speed:.0f} deg/s")
        for name, p in moves:
            print(f"  {name:28s} {p.times[-1]:5.1f} s   end (deg) {np.round(np.degrees(p.traj[-1]), 1)}")

        if args.target is not None:
            arm.data.mocap_pos[0] = args.target
        # Preview first, in its own window. You close it; the real run then has no GUI,
        # so a viewer/graphics crash can never happen while the arm is powered.
        with mujoco.viewer.launch_passive(arm.model, arm.data) as viewer:
            print("previewing in the viewer (sim only) - close the window when you've seen it")
            while viewer.is_running():
                preview(arm, moves, viewer, arm.lim.dt)
                time.sleep(1.0)
        if not args.execute:
            print("dry run done. Add --execute to run it on the arm.")
            return

        print("\nREAL ARM WILL MOVE. Clear the area, keep a hand near the power switch.")
        if input("Type 'go' to start (anything else cancels): ").strip().lower() != "go":
            print("cancelled, arm untouched")
            return
        try:
            execute(arm, real, moves, None, q_rest)
        except (SafetyStop, KeyboardInterrupt, Exception) as e:
            try:
                real.stop_and_hold()
            finally:
                print(f"\nSTOPPED: {type(e).__name__}: {e}")
                print("Arm is HOLDING its position (torque on).")
                input("Support the arm with your hand, then press Enter to release torque...")
                real.release()
                print("torque off")


if __name__ == "__main__":
    main()
