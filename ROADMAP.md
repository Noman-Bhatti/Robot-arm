# Roadmap: the SO-101 copies my arm via a camera

**Goal:** a webcam watches a person's arm (MediaPipe Pose) and the robot's gripper
follows their wrist, position and rotation, first in MuJoCo, then on the real arm.

**Approach:** `robot/so101_teleop.py` already makes the sim and real arm follow a moving 3D
point, with safety checks. Today that point is a sphere dragged with the mouse. This
project replaces the mouse with a wrist, and reuses the IK, safety and motor code.

## Milestones

Finish each one before starting the next.

- [x] **1. See the arm.** Webcam + MediaPipe Pose, with shoulder, elbow and wrist drawn
  on the video, plus wrist rotation from the MediaPipe hand model. No robot code.
  - Done when: it tracks steadily for 30 s, hiding the arm shows "lost", and turning the
    palm changes the rotation smoothly.
- [x] **2. Get a clean signal.** Wrist position minus shoulder position in 3D and
  wrist rotation, smoothed and recorded to a file.
  - Done when: jitter with the arm held still has been measured and written down here,
    and left/right, up/down and forward/back have the correct signs.
  - Measured 2026-12-26, arm held still for 16 s at 15 fps (`20261226-170829.csv`), typical
    wobble raw -> smoothed: right 0.74 -> 0.59 cm, up 0.78 -> 0.56 cm, forward
    1.09 -> 0.76 cm, rotation 1.31 -> 1.07 deg. Smoothing cuts the frame-to-frame shake by
    about 60%; the rest is mostly slow drift of 1-2 cm and 4 deg.
- [ ] **3. Move only the sphere.** Map wrist motion to robot coordinates and scale it to
  the robot's reach.
  - Done when: a box can be traced in the air and the sphere stays in the workspace.
- [ ] **4. Sim arm follows a recording.** Play a file from milestone 2 through the
  teleop loop.
  - Done when: the same recording gives the same result every time, with no unsafe
    poses, and the loop keeps up with its 20 ms cycle.
- [ ] **5. Sim arm follows live.**
  - Done when: it runs for 2 minutes, and holds still when tracking drops.
- [ ] **6. Real arm, left/right and up/down only.** Slow, with depth fixed.
  - Done when: it follows smoothly and returns to rest safely.
- [ ] **7. Real arm in full 3D,** then open/closed hand = open/closed claw.
  - Done when: it can pick up an object.

## Design decisions

- **Follow the wrist position, not each joint angle.** The SO-101's joints don't match a
  human arm's, and the IK already takes positions. The wrist is measured relative to the
  shoulder, so moving the whole body doesn't move the robot.
- **Relative motion with a "clutch".** Hold a key to follow; movement counts from
  wherever the hand is when the key is pressed. Otherwise the arm would head for the
  hand's position as soon as it starts.
- **Wrist rotation drives the `wrist_roll` joint directly.** The IK only solves for
  position, so rotation is a separate input. To be added in milestone 4.
- **Open/closed hand comes later.** Tracking movement and rotation comes first.
- **The robot faces you, with two modes.** Mirror: it moves like your mirror image. Actual:
  your right is its right.
- **Losing tracking means "hold still".** The teleop loop currently treats a silent
  viewer as "finished, go home", so the camera needs a separate tracking-lost state.
- **Run the camera code in Windows Python.** WSL2 doesn't normally see webcams.

## Known risks

- **Depth is noisy.** MediaPipe estimates it from a single camera, so forward/back will be
  much worse than the other directions. Milestone 6 fixes depth for this reason. If it is
  still too noisy in milestone 7, use a depth camera or a second camera.
  Being tested: distance from how big the hand looks, instead of the body model's guess.
- **Constant replanning.** The teleop loop replans whenever the target moves more than
  0.1 mm, and a hand never stops moving. It may not fit in 20 ms; check in milestone 4.
- **Lag.** The default limit is 20 deg/s, so the robot will trail a normal arm movement.
  Move slowly, and only raise the limit once milestone 6 is solid.
- **Gripper.** The current code never powers the gripper motor, so milestone 7 needs new,
  guarded gripper commands in `robot/so101_real.py`.
