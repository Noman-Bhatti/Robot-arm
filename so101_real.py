"""Connection to the real SO-101 through LeRobot's motor bus.

READ-ONLY for now: this module never enables torque and never writes a goal
position. It reads joint angles (LeRobot DEGREES mode: 0 = middle of the
calibrated range, the same convention as the so101_new_calib MuJoCo model) and
converts them to the simulator's radians.
"""
import json
from pathlib import Path

import numpy as np
from lerobot.motors import Motor, MotorCalibration, MotorNormMode, SerialMotorsBus

from so101_ik import ARM_JOINTS

PORT = "/dev/ttyACM0"
CALIBRATION = Path("~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower.json").expanduser()

# Real-degrees -> sim-radians mapping, per joint:  q_sim = SIGN * radians(deg) + OFFSET
# Start at identity; fix these from the mirror test if a joint moves the wrong way
# or sits at a constant offset from the model.
SIGN = np.ones(len(ARM_JOINTS))
OFFSET = np.zeros(len(ARM_JOINTS))


class RealSO101:
    def __init__(self, port=PORT, calibration=CALIBRATION):
        cal = {k: MotorCalibration(**v) for k, v in json.loads(Path(calibration).read_text()).items()}
        deg = MotorNormMode.DEGREES
        motors = {name: Motor(i + 1, "sts3215", deg) for i, name in enumerate(ARM_JOINTS)}
        motors["gripper"] = Motor(6, "sts3215", MotorNormMode.RANGE_0_100)
        self.bus = SerialMotorsBus(port=port, motors=motors, calibration=cal)

    def connect(self):
        self.bus.connect()
        if not self.bus.is_calibrated:
            self.bus.disconnect(disable_torque=False)
            raise RuntimeError("calibration in the motors does not match the file: run lerobot-calibrate")

    def disconnect(self):
        self.bus.disconnect(disable_torque=False)      # leave torque exactly as it was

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

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.disconnect()
