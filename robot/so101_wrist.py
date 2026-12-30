"""Milestone 3: your wrist moves the sphere in the sim. The robot arm stays still.

    python robot/so101_wrist.py          then, in another terminal, one of:

    python camera/play_recording.py camera/recordings/20261226-170734.csv
    C:\\Users\\PC\\robot-cam-venv\\Scripts\\python.exe camera/arm_tracker.py     (hold space to move)

The robot faces you, and reaching towards the camera makes it reach towards you. Two modes,
picked in the tracker window (or --mirror when playing a recording):
  mirror   like a mirror: move to your right and it moves to the right of the screen
  actual   like a person facing you: your right is ITS right, so the left of the screen

Green sphere = following. Gray = holding (space released, arm lost, or nothing is sending).
The blue outline is the safe zone in front of the robot: the sphere can't leave it. The dots are its path.

Both programs must run in Windows, or both in WSL: the link is local to one of them.
"""
import json
import socket
import time
from collections import deque

import mujoco
import mujoco.viewer
import numpy as np

from so101_ik import READY, SO101

ADDRESS = ("127.0.0.1", 5005)    # the same in camera/wrist_link.py
STALE = 0.3                      # s without a message = hold

SCALE = 0.6                      # robot movement / your movement
DEADBAND = 0.005                 # m, ignore smaller sphere movements (tracking drift)
# Safe zone: a wedge around the robot's shoulder, about as wide as a webcam can follow
SHOULDER = np.array([0.0388, 0.0])           # m, x and y of the axis the arm turns around
REACH = (0.17, 0.38)                         # m, how far out from the shoulder
SIDE = np.radians(45)                        # to each side of straight ahead
HEIGHT = (0.08, 0.32)                        # m above the table
ROLL_LIMIT = 150                 # deg, the wrist_roll joint turns about -157..163
TO_ROBOT = np.array([[0, 0, 1],              # x = your forward
                     [-1, 0, 0],             # y = minus your right
                     [0, 1, 0]])             # z = your up

GREEN = [0.1, 0.9, 0.1, 0.8]
GRAY = [0.6, 0.6, 0.6, 0.8]


def zone_point(reach, side, height):
    """A point given as distance out (m), angle to the side (rad) and height (m)."""
    return np.array([SHOULDER[0] + reach * np.cos(side), SHOULDER[1] + reach * np.sin(side), height])


CENTER = zone_point(sum(REACH) / 2, 0.0, sum(HEIGHT) / 2)


def clamp(p):
    """p itself if it is in the safe zone, otherwise a point on the zone's edge."""
    x, y = p[:2] - SHOULDER
    # Inside the zone x is never below this. Using it as a minimum stops the angle from
    # flipping from one side to the other when p is right next to the shoulder.
    side = np.clip(np.arctan2(y, max(x, REACH[0] * np.cos(SIDE))), -SIDE, SIDE)
    return zone_point(np.clip(np.hypot(max(x, 0.0), y), *REACH), side, np.clip(p[2], *HEIGHT))


class WristMap:
    """Wrist movement -> a target for the robot: self.target (m) and self.roll (deg).

    Movement counts from where your wrist was when following (re)started, so pressing the
    clutch, or being found again after a loss, never makes the target jump."""

    def __init__(self):
        self.target, self.roll = CENTER.copy(), 0.0
        self.start = None                            # (wrist, target) when following began
        self.start_roll = None                       # (hand roll, self.roll) when following began
        self.mirror = False

    def update(self, move, roll, following, mirror=False):
        if not following or mirror != self.mirror:   # a new mode also starts from here
            self.start = self.start_roll = None
            self.mirror = mirror
        if not following:
            return
        move = np.asarray(move, float)
        if mirror:                                   # swap left/right, which also reverses rotation
            move, roll = move * [-1, 1, 1], -roll
        if self.start is None:
            self.start = (move, self.target.copy())
        wrist0, target0 = self.start
        want = clamp(target0 + SCALE * TO_ROBOT @ (move - wrist0) / 100)
        step = want - self.target
        size = np.linalg.norm(step)
        if size > DEADBAND:                          # trail behind by DEADBAND: no jumps
            self.target = clamp(self.target + step * (1 - DEADBAND / size))

        if np.isfinite(roll):                        # NaN = hand not seen yet
            if self.start_roll is None:
                self.start_roll = (roll, self.roll)
            hand0, roll0 = self.start_roll
            self.roll = float(np.clip(roll0 + roll - hand0, -ROLL_LIMIT, ROLL_LIMIT))


class WristReceiver:
    def __init__(self):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.socket.bind(ADDRESS)
        self.socket.setblocking(False)
        self.last_heard = -np.inf

    def newest(self):
        """The newest message since the last call, or None."""
        message = None
        while True:
            try:
                message = json.loads(self.socket.recv(4096))
                self.last_heard = time.perf_counter()
            except BlockingIOError:
                return message

    def silent(self):
        return time.perf_counter() - self.last_heard > STALE

    def close(self):
        self.socket.close()


def draw_extras(scene, path):
    """The safe zone's outline and the sphere's path, drawn on top of the model."""
    def new_geom(kind, color):
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, kind, np.full(3, 0.003), np.zeros(3), np.eye(3).flatten(),
                            np.array(color, np.float32))
        scene.ngeom += 1
        return geom

    def line(points):
        for a, b in zip(points, points[1:]):
            geom = new_geom(mujoco.mjtGeom.mjGEOM_CAPSULE, [0.2, 0.5, 1, 0.6])
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0015, a, b)

    scene.ngeom = 0
    for p in path:
        new_geom(mujoco.mjtGeom.mjGEOM_SPHERE, [1, 0.6, 0, 1]).pos[:] = p
    for height in HEIGHT:
        for reach in REACH:
            line([zone_point(reach, side, height) for side in np.linspace(-SIDE, SIDE, 13)])
        for side in (-SIDE, SIDE):
            line([zone_point(reach, side, height) for reach in REACH])
    for reach in REACH:
        for side in (-SIDE, SIDE):
            line([zone_point(reach, side, height) for height in HEIGHT])


def main():
    arm = SO101()
    marker = arm.model.geom("target_marker").id
    wrist, link, path = WristMap(), WristReceiver(), deque(maxlen=300)
    following, last_print = False, 0.0
    print("waiting for the tracker or a recording. Close the viewer to stop.")
    try:
        with mujoco.viewer.launch_passive(arm.model, arm.data) as viewer:
            with viewer.lock():
                arm._set(READY)
                viewer.cam.lookat[:] = [0.15, 0, 0.15]
                # from the front and well above, so forward/back is visible too
                viewer.cam.azimuth, viewer.cam.elevation, viewer.cam.distance = 180, -40, 1.0
            while viewer.is_running():
                t0 = time.perf_counter()
                message = link.newest()
                if message is not None:
                    following = message["tracked"] and message["follow"]
                    wrist.update(message["move"], message["roll"], following, message["mirror"])
                elif link.silent() and following:
                    following = False
                    wrist.update(None, None, False)
                if not path or np.linalg.norm(wrist.target - path[-1]) > 0.004:
                    path.append(wrist.target)
                with viewer.lock():
                    arm.data.mocap_pos[0] = wrist.target
                    arm.model.geom_rgba[marker] = GREEN if following else GRAY
                    mujoco.mj_forward(arm.model, arm.data)
                    draw_extras(viewer.user_scn, path)
                viewer.sync()
                if t0 - last_print > 0.25:
                    x, y, z = wrist.target * 100
                    print(f"{'following' if following else 'holding  '}  x {x:+5.1f}  y {y:+5.1f}  z {z:+5.1f} cm"
                          f"   rotation {wrist.roll:+5.0f} deg ", end="\r", flush=True)
                    last_print = t0
                time.sleep(max(0.0, arm.lim.dt - (time.perf_counter() - t0)))
    finally:
        link.close()
    print("\nviewer closed")


if __name__ == "__main__":
    main()
