"""Visual check: drives the iiwa through a motion and overlays a marker at
each of forward_kinematics()'s computed joint positions. If the solver is
correct, every marker should sit exactly on the corresponding real joint of
the rendered arm as it moves."""

import math
import time

import pybullet as p
import pybullet_data

from kinematics import NUM_JOINTS, forward_kinematics

DURATION_SECONDS = 30
MARKER_RADIUS = 0.04
MARKER_COLOR = [0.0, 1.0, 0.0, 1.0]
LINK_ALPHA = 0.35


def main():
    p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.loadURDF("plane.urdf")
    robot = p.loadURDF("kuka_iiwa/model.urdf", basePosition=[0, 0, 0], useFixedBase=True)

    # Make the arm semi-transparent so markers buried inside a joint's
    # housing are still visible, instead of being fully depth-occluded.
    for shape in p.getVisualShapeData(robot):
        link_index = shape[1]
        rgba = list(shape[7])
        rgba[3] = LINK_ALPHA
        p.changeVisualShape(robot, link_index, rgbaColor=rgba)

    marker_shape = p.createVisualShape(p.GEOM_SPHERE, radius=MARKER_RADIUS, rgbaColor=MARKER_COLOR)
    markers = [
        p.createMultiBody(baseMass=0, baseVisualShapeIndex=marker_shape)
        for _ in range(NUM_JOINTS)
    ]

    start = time.time()
    while time.time() - start < DURATION_SECONDS:
        t = time.time() - start
        joint_angles = [0.6 * math.sin(t + 0.5 * i) for i in range(NUM_JOINTS)]

        for joint_index, angle in enumerate(joint_angles):
            p.resetJointState(robot, joint_index, angle)

        transforms = forward_kinematics(joint_angles)
        for marker, transform in zip(markers, transforms):
            position = transform[:3, 3]
            p.resetBasePositionAndOrientation(marker, position, [0, 0, 0, 1])

        p.stepSimulation()
        time.sleep(1.0 / 240.0)

    p.disconnect()


if __name__ == "__main__":
    main()
