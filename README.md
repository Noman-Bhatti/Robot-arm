# Robot arm

An SO-101 robot arm: safety-checked motion in MuJoCo and on the real arm. Next goal: the
arm copies a person's arm through a webcam (see [ROADMAP.md](ROADMAP.md)).

| Folder | What's in it |
|---|---|
| [robot/](robot/) | Simulation, inverse kinematics, safety checks and real arm control |
| [camera/](camera/) | Webcam and MediaPipe arm tracking |
| [coursework/](coursework/) | Earlier weekly tasks, not used by the other two |

## Running it

Run everything from this folder. `robot/` and `camera/` need **separate Python
environments**, because MediaPipe and LeRobot use different OpenCV versions. Each folder
has its own `requirements.txt`.

| To do this | Run |
|---|---|
| Drag a sphere, the sim arm follows | `python robot/so101_teleop.py` |
| Same, and **the real arm moves** | `python robot/so101_teleop.py --execute` |
| Move the real arm by hand, the sim copies it | `python robot/so101_mirror.py` |
| Preview a move to a point (reads the real arm, doesn't move it) | `python robot/so101_execute.py --target 0.25 0.10 0.15` |
| Sim demo of safe and rejected targets | `python robot/ik_safe_demo.py` |
| Track your arm on the webcam | `C:\Users\PC\robot-cam-venv\Scripts\python.exe camera/arm_tracker.py` |
| Your wrist moves a sphere in the sim (arm stays still) | `python robot/so101_wrist.py`, plus the tracker or a recording |
| **The sim arm follows your wrist** | `python robot/so101_follow.py`, plus the tracker or a recording |
| Same, and **the real arm moves** (left/right and up/down only) | `python robot/so101_follow.py --execute` |
| Measure how well it follows a recording | `python robot/so101_follow.py --report camera/recordings/20261226-180947.csv` |
| Play back a recording to either one | `python camera/play_recording.py camera/recordings/20261226-180947.csv` |
| Measure tracking wobble | `C:\Users\PC\robot-cam-venv\Scripts\python.exe camera/measure_wobble.py` |
| Test the robot's safety checks | `python -m pytest robot` |

Camera scripts run in Windows Python, since WSL2 doesn't normally see webcams.
