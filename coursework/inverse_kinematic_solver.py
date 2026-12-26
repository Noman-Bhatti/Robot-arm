"""Task 3: SO-101 arm (MuJoCo Menagerie) - kinematic chain, FK, IK to a target, singularities, video.
Run:  python coursework/inverse_kinematic_solver.py
"""
from pathlib import Path
import mujoco
import numpy as np
import imageio.v2 as imageio

# Load the robot (scene = Menagerie SO-101 + a red target ball)
HERE = Path(__file__).parent
model = mujoco.MjModel.from_xml_path(str(HERE.parent / "robot/robotstudio_so101/task3_scene.xml"))
data = mujoco.MjData(model)
EE = model.site("gripperframe").id      # gripper tip
ARM = 5                                 # arm joints (6th is the gripper)

TARGET = np.array([0.25, 0.10, 0.15])   # metres


def fk(q):
    """Joint angles -> tip position."""
    data.qpos[:ARM] = q
    mujoco.mj_forward(model, data)
    return data.site_xpos[EE].copy()


def jacobian():
    """How the tip moves for a small turn of each joint."""
    jacp = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, None, EE)
    return jacp[:, :ARM]


def manipulability(J):
    """Near 0 = singular."""
    return np.sqrt(max(np.linalg.det(J @ J.T), 0.0))   # max(): avoid sqrt of a tiny negative from rounding


def ik(q, log=False):
    """Nudge the joints towards the target until the tip is within 0.1 mm."""
    lo, hi = model.jnt_range[:ARM].T
    path = [q.copy()]                             # saved for the video
    for it in range(200):
        e = TARGET - fk(q)                        # distance to target
        J = jacobian()
        if log:
            print(f"{it:4d} | {np.linalg.norm(e)*1000:10.3f} | {manipulability(J):.2e}       | {np.round(np.degrees(q), 1)}")
        if np.linalg.norm(e) < 1e-4:
            break
        q = q + 0.5 * np.linalg.pinv(J) @ e       # half steps: full ones can overshoot into joint limits (e.g. the 2nd start below)
        q = np.clip(q, lo, hi)                    # stay within joint limits
        path.append(q.copy())
    return q, path


# ---------- 1) Kinematic chain ----------
print("Kinematic chain at zero pose (world frame):")
fk(np.zeros(ARM))
for j in range(model.njnt):                   # xanchor / xaxis = joint position / axis in world frame
    body = model.jnt_bodyid[j]
    print(f"  {model.joint(j).name:14s} body={model.body(body).name:12s} parent={model.body(model.body_parentid[body]).name:10s}"
          f" origin={np.round(data.xanchor[j], 3)}  axis={np.round(data.xaxis[j], 2)}"
          f"  range(deg)={np.round(np.degrees(model.jnt_range[j]), 0)}")
print("  EE site at zero pose:", np.round(data.site_xpos[EE], 4))

# ---------- 2) Forward kinematics ----------
q = np.array([0.5, -0.5, 0.5, 0.5, 0.0])
print(f"FK q={q} -> EE position {np.round(fk(q), 4)} m")

# ---------- 3) Inverse kinematics ----------
print("\niter | error (mm) | manipulability | joint angles (deg)")
q, path = ik(np.zeros(ARM), log=True)
print(f"Final EE {np.round(fk(q), 5)} m, target {TARGET} m, joint angles {np.round(np.degrees(q), 1)} deg")
print("Contacts (collisions) at final pose:", data.ncon)

# Different start -> different joint angles (IK not unique)
q2, _ = ik(np.array([0.8, -0.3, 1.5, -0.8, -1.5]))   # any different start pose, chosen arbitrarily
print(f"Second IK solution (other start): {np.round(np.degrees(q2), 1)} deg, error {np.linalg.norm(TARGET - fk(q2))*1000:.3f} mm")

# ---------- 4) Singularity: straighten the elbow ----------
print("\nelbow (deg) | manipulability")
for elbow in [0, -30, -60, -73.5, -90]:          # -73.5 = fully straight; -90 shows it recovering past that
    # wrist at 2 deg, not 0: the SO-101's wrist sits slightly off the forearm's line at 0,
    # so 2 deg is what makes the arm fully straight (sharpest singularity)
    fk(np.radians([0, 0, elbow, 2, 0]))
    print(f"{elbow:11.1f} | {manipulability(jacobian()):.2e}")
print("-> at about -73.5 deg the arm is fully stretched: manipulability ~ 0 (boundary singularity).")

# ---------- 5) Video of the IK motion ----------
data.mocap_pos[0] = TARGET                        # red ball on the target
renderer = mujoco.Renderer(model, height=480, width=640)
with imageio.get_writer(str(HERE / "ik_demo.mp4"), fps=30) as video:
    for a, b in zip(path[:-1], path[1:]):         # blend between IK steps so the motion is smooth
        for s in np.linspace(0, 1, 15):
            fk(a + s * (b - a))
            renderer.update_scene(data)
            video.append_data(renderer.render())
print("Saved ik_demo.mp4")

# ---------- 6) Live viewer (opens a MuJoCo window and loops the IK motion; close the window to exit) ----------
import time
import mujoco.viewer

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        for a, b in zip(path[:-1], path[1:]):
            for s in np.linspace(0, 1, 15):
                fk(a + s * (b - a))
                viewer.sync()
                time.sleep(1 / 30)
        time.sleep(1.5)
        for s in np.linspace(1, 0, 40):               # return to zero pose, then replay
            fk(s * path[-1])
            viewer.sync()
            time.sleep(1 / 30)
