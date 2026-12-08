"""Connection to the real SO-101 through LeRobot's motor bus.

Reading is always safe. Commanding goes only through the guarded methods at the
bottom (hold_here / command_q / release), which the executor script uses:
  * torque is only ever enabled AFTER Goal_Position has been set to the present
    position, so enabling torque can never make the arm jump
  * every command is clamped to the calibrated tick range
  * a command more than MAX_STEP_DEG away from where the arm actually is, is refused
  * only the 5 arm motors are ever torqued; the gripper is left alone

Angles: LeRobot DEGREES mode (0 = middle of the calibrated range), the same
convention as the so101_new_calib MuJoCo model.
"""
import json
import os
from pathlib import Path

import numpy as np
from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus      # the SO-101's STS3215 servos

from so101_ik import ARM_JOINTS

PORT = "COM3" if os.name == "nt" else "/dev/ttyACM0"     # Windows / Linux
CALIBRATION = Path("~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower.json").expanduser()
TICKS_PER_TURN = 4095            # STS3215 resolution - 1, as LeRobot uses for DEGREES
MAX_STEP_DEG = 8.0               # refuse any command further than this from the present position

# Real-degrees -> sim-radians mapping, per joint:  q_sim = SIGN * radians(deg) + OFFSET
# Identity confirmed by the mirror test (all joints followed the right way).
SIGN = np.ones(len(ARM_JOINTS))
OFFSET = np.zeros(len(ARM_JOINTS))


class SafetyStop(RuntimeError):
    pass


class RealSO101:
    def __init__(self, port=None, calibration=CALIBRATION):
        port = port or PORT
        self.cal = {k: MotorCalibration(**v) for k, v in json.loads(Path(calibration).read_text()).items()}
        deg = MotorNormMode.DEGREES
        motors = {name: Motor(i + 1, "sts3215", deg) for i, name in enumerate(ARM_JOINTS)}
        motors["gripper"] = Motor(6, "sts3215", MotorNormMode.RANGE_0_100)
        self.bus = FeetechMotorsBus(port=port, motors=motors, calibration=self.cal)

    # ---------- connection ----------
    def connect(self):
        self.bus.connect()
        if not self.bus.is_calibrated:
            self.bus.disconnect(disable_torque=False)
            raise RuntimeError("calibration in the motors does not match the file: run lerobot-calibrate")

    def disconnect(self):
        self.bus.disconnect(disable_torque=False)      # leave torque exactly as it was

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.disconnect()

    # ---------- reading ----------
    def torque_enabled(self):
        return self.bus.sync_read("Torque_Enable", normalize=False)

    def read_degrees(self):
        """All 6 motors in LeRobot units (arm: degrees, gripper: 0-100)."""
        return self.bus.sync_read("Present_Position")

    def read_q(self):
        """Arm joints as the simulator's q (radians), with SIGN/OFFSET applied."""
        pos = self.read_degrees()
        deg = np.array([pos[j] for j in ARM_JOINTS])
        return SIGN * np.radians(deg) + OFFSET

    def read_gripper(self, sim_range):
        """Gripper as a sim joint angle (rad). LeRobot reports 0 (closed) .. 100 (open);
        mapped linearly onto the sim gripper joint's range."""
        g = self.bus.sync_read("Present_Position", "gripper")["gripper"]
        lo, hi = sim_range
        return lo + (hi - lo) * np.clip(g, 0, 100) / 100

    # ---------- conversions ----------
    def _q_to_ticks(self, q):
        deg = np.degrees((np.asarray(q, float) - OFFSET) / SIGN)
        ticks = {}
        for j, d in zip(ARM_JOINTS, deg):
            c = self.cal[j]
            t = int(round(d * TICKS_PER_TURN / 360 + (c.range_min + c.range_max) / 2))
            ticks[j] = int(np.clip(t, c.range_min, c.range_max))
        return ticks

    # ---------- commanding (guarded) ----------
    def hold_here(self):
        """Set every arm goal to the present position, verify it, THEN enable torque.
        The arm stiffens in place without moving."""
        mode = self.bus.sync_read("Operating_Mode", ARM_JOINTS, normalize=False)
        if any(m != 0 for m in mode.values()):
            raise SafetyStop(f"motors not in position mode (0): {mode}; run LeRobot once to configure them")
        present = self.bus.sync_read("Present_Position", ARM_JOINTS, normalize=False)
        self.bus.sync_write("Goal_Position", present, normalize=False)
        goal = self.bus.sync_read("Goal_Position", ARM_JOINTS, normalize=False)
        bad = {j: (goal[j], present[j]) for j in ARM_JOINTS if abs(goal[j] - present[j]) > 3}
        if bad:
            raise SafetyStop(f"goal != present before torque-on, refusing: {bad}")
        self.bus.enable_torque(ARM_JOINTS)
        return present

    def command_q(self, q):
        """Send one arm goal (sim radians). Refuses if any joint goal is more than
        MAX_STEP_DEG from the arm's present position. Returns the present q."""
        q_now = self.read_q()
        step = np.degrees(np.abs(np.asarray(q) - q_now))
        if step.max() > MAX_STEP_DEG:
            j = int(step.argmax())
            raise SafetyStop(f"{ARM_JOINTS[j]}: command is {step[j]:.1f} deg from present position "
                             f"(> {MAX_STEP_DEG}); arm is lagging or blocked")
        self.bus.sync_write("Goal_Position", self._q_to_ticks(q), normalize=False)
        return q_now

    def stop_and_hold(self):
        """Freeze where the arm is right now (torque stays on, arm does not drop)."""
        present = self.bus.sync_read("Present_Position", ARM_JOINTS, normalize=False)
        self.bus.sync_write("Goal_Position", present, normalize=False)

    def release(self):
        """Torque off on the arm motors. The arm goes limp: only call when it is
        resting on itself, or while you are holding it."""
        self.bus.disable_torque(ARM_JOINTS, num_retry=5)
