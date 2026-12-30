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
- [x] **3. Move only the sphere.** Map wrist motion to robot coordinates and scale it to
  the robot's reach.
  - Done when: a box can be traced in the air and the sphere stays in the workspace.
- [x] **4. Sim arm follows a recording.** Play a file from milestone 2 through the
  teleop loop.
  - Done when: the same recording gives the same result every time, with no unsafe
    poses, and the loop keeps up with its 20 ms cycle.
  - Measured on `20261226-180947.csv` (30 fps, 75 s): no unsafe poses, under 1 ms per step.
    Typical gap from gripper to sphere 0.4 cm at 20 deg/s (worst 10%: 2.9 cm), 0.1 cm at
    40 deg/s (0.8 cm).
- [x] **5. Sim arm follows live.**
  - Done when: it runs for 2 minutes, and holds still when tracking drops.
- [ ] **5b. Fix the self-collision check** in `robot/so101_ik.py`, before the real arm follows.
  - The 15 mm clearance is sometimes missed: 4 of 400 random poses got through, the closest
    at 5.7 mm. Measure the gaps directly (`mj_geomDistance`) instead of relying on contacts.
  - The fixed base has no collision shape, so hitting it is never noticed.
  - `test_check_pose_flags_self_collision` fails: the pose is rejected, but for
    shoulder <-> gripper instead of shoulder <-> wrist (really 9.6 mm, not reported).
  - Following inside the safe box is not affected: smallest gap 24 mm in 500 poses.
  - Done when: all tests pass, with new ones for both problems.
- [ ] **6. Real arm, left/right and up/down only.** Slow, with depth fixed.
  - Done when: it follows smoothly and returns to rest safely.
- [ ] **7. Real arm in full 3D,** then open/closed hand = open/closed claw.
  - Done when: it can pick up an object.

## Design decisions

- **Follow the wrist position, not each joint angle.** The SO-101's joints don't match a
  human arm's, and the IK already takes positions. Moving or
  leaning the whole body moves the robot too.
- **Relative motion with a "clutch".** Hold a key to follow; movement counts from
  wherever the hand is when the key is pressed. Otherwise the arm would head for the
  hand's position as soon as it starts.
- **Wrist rotation drives the `wrist_roll` joint directly.** The IK only solves for
  position, so rotation is a separate input. To be added in milestone 4.
- **The hand is measured from the camera,** not from the shoulder: distance from how big it
  looks, right/up from where it is in the picture. The body model only picks which hand.
- **Open/closed hand comes later.** Tracking movement and rotation comes first.
- **The robot faces you, with two modes.** Mirror: it moves like your mirror image. Actual:
  your right is its right.
- **The safe zone is a wedge in front of the robot,** not a box: 45 deg to each side, 16-38 cm
  out from its shoulder, 8-32 cm high, at a scale of 0.6. It matches what the webcam sees.
  The first box was only 10 cm deep and cut off 46% of the movement in a recording.
- **Losing tracking means "hold still".** The teleop loop currently treats a silent
  viewer as "finished, go home", so the camera needs a separate tracking-lost state.
- **Run the camera code in Windows Python.** WSL2 doesn't normally see webcams.

## Known risks

- **Depth needs the hand in view.** It comes from how big the hand looks, not from the body
  model. Measured on three 20 cm reaches (`20261226-175130.csv`): body model +4.1 cm on
  average with 3-4 cm wobble, hand size +19.6 cm with 0.3-0.6 cm wobble. Moving 20 cm
  sideways still shows about 6 cm of depth change. Distance is from the camera, not the
  shoulder, so leaning forward counts as reaching.
- **Webcam only.** Decided: no phone, markers or depth camera.
- **Lag.** The default limit is 20 deg/s, so the robot will trail a normal arm movement.
  Move slowly, and only raise the limit once milestone 6 is solid.
- **Gripper.** The current code never powers the gripper motor, so milestone 7 needs new,
  guarded gripper commands in `robot/so101_real.py`.
