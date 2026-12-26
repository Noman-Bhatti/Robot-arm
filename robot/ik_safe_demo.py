"""Safe IK demo in MuJoCo: REST -> each target -> REST, with every move planned,
checked and run through the physics servos. Unsafe targets are rejected and skipped.

Run:  python robot/ik_safe_demo.py              (opens the viewer)
      python robot/ik_safe_demo.py --no-viewer  (report only)
"""
import argparse
import time

import numpy as np

from so101_ik import REST, SO101

TARGETS = [
    [0.25, 0.10, 0.15],    # the coursework target
    [0.20, -0.15, 0.05],   # low, to the right
    [0.00, 0.25, 0.10],    # far to the side (big pan move)
    [0.60, 0.00, 0.10],    # out of reach            -> should be rejected
    [0.25, 0.10, -0.02],   # below the table         -> should be rejected
    [0.05, 0.00, 0.05],    # inside the robot's base -> should be rejected
]


def run(arm, viewer=None):
    q = REST.copy()
    for target in TARGETS + [None]:                     # None = return to REST
        if target is None:
            label, plan = "back to REST", arm.plan_joints(REST, q)
        else:
            label, plan = str(target), arm.plan(target, q)
        if not plan.ok:
            print(f"\n{label}: REJECTED")
            for p in plan.problems:
                print("   -", p)
            continue

        if target is not None:
            arm.data.mocap_pos[0] = target              # red ball on the target
        report = arm.simulate(plan, q_start=q, viewer=viewer, realtime=viewer is not None)
        print(f"\n{label}: OK  ({plan.times[-1]:.1f} s move)")
        print(f"   joints (deg)        {np.round(np.degrees(plan.q_goal), 1)}")
        if plan.ik is not None:
            print(f"   IK                  {plan.ik.iterations} iters, {plan.ik.error*1000:.2f} mm")
        print(f"   physics tracking    max {report['max_tracking_err_deg']:.3f} deg, "
              f"tip off by {report['final_tip_err_mm']:.2f} mm after settling")
        print(f"   peak servo effort   {report['peak_force_frac']*100:.0f}% of limit, "
              f"contact during move: {report['contact']}")
        q = plan.q_goal
        if viewer is not None:
            if not viewer.is_running():
                return
            time.sleep(1.0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-viewer", action="store_true")
    args = ap.parse_args()
    arm = SO101()
    if args.no_viewer:
        run(arm)
    else:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(arm.model, arm.data) as v:
            run(arm, v)
            while v.is_running():                       # keep the window open at the end
                time.sleep(0.1)
