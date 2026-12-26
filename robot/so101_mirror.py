"""Mirror test: the MuJoCo arm follows your REAL arm, read-only (torque stays off).

Move each joint of the real arm by hand, one at a time, and check that the sim
joint moves the same way by the same amount. If a joint goes the wrong way,
flip its SIGN in so101_real.py; if it is consistently off, set its OFFSET.

Run:  python robot/so101_mirror.py      (close the viewer window to stop)
"""
import time

import mujoco
import mujoco.viewer
import numpy as np

from so101_ik import ARM_JOINTS, SO101
from so101_real import RealSO101

arm = SO101()
arm.model.geom_margin[:] = 0                 # show real contacts only, not the clearance zone
grip = arm.model.joint("gripper")
grip_adr, grip_range = grip.qposadr[0], grip.range.copy()

with RealSO101() as real:
    print("torque:", real.torque_enabled(), "(expected all 0: arm is free to move by hand)")
    print("".join(f"{j:>15s}" for j in ARM_JOINTS) + "   problems")
    with mujoco.viewer.launch_passive(arm.model, arm.data) as v:
        last_print = 0.0
        while v.is_running():
            q = real.read_q()
            arm._set(q)
            arm.data.qpos[grip_adr] = real.read_gripper(grip_range)   # display only, not used by IK
            mujoco.mj_kinematics(arm.model, arm.data)
            v.sync()
            if time.time() - last_print > 0.25:
                problems = arm.check_pose(q)
                note = problems[0] if problems else "ok"
                print("".join(f"{d:15.1f}" for d in np.degrees(q)) + "   " + note, end="\r", flush=True)
                last_print = time.time()
            time.sleep(0.02)
print()
