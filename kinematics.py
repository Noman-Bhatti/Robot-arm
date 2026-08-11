"""Forward kinematics for the 7-joint KUKA LBR iiwa loaded from
pybullet_data's kuka_iiwa/model.urdf.

Each joint's fixed origin (xyz translation + rpy rotation) is taken directly
from that URDF, so the resulting chain matches PyBullet's own kinematics
exactly rather than a re-derived Denavit-Hartenberg table.
"""

import numpy as np

NUM_JOINTS = 7

# Per-joint fixed origin (parent link -> joint frame), from kuka_iiwa/model.urdf.
_JOINT_ORIGIN_XYZ = np.array([
    [0.0, 0.0, 0.1575],
    [0.0, 0.0, 0.2025],
    [0.0, 0.2045, 0.0],
    [0.0, 0.0, 0.2155],
    [0.0, 0.1845, 0.0],
    [0.0, 0.0, 0.2155],
    [0.0, 0.081, 0.0],
])

_JOINT_ORIGIN_RPY = np.array([
    [0.0, 0.0, 0.0],
    [1.57079632679, 0.0, 3.14159265359],
    [1.57079632679, 0.0, 3.14159265359],
    [1.57079632679, 0.0, 0.0],
    [-1.57079632679, 3.14159265359, 0.0],
    [1.57079632679, 0.0, 0.0],
    [-1.57079632679, 3.14159265359, 0.0],
])

# All seven joints rotate about their own local Z axis (URDF <axis xyz="0 0 1"/>).

JOINT_LIMITS = np.array([
    [-2.96705972839, 2.96705972839],
    [-2.09439510239, 2.09439510239],
    [-2.96705972839, 2.96705972839],
    [-2.09439510239, 2.09439510239],
    [-2.96705972839, 2.96705972839],
    [-2.09439510239, 2.09439510239],    
    [-3.05432619099, 3.05432619099],
])


def _rotation_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([
        [1.0, 0.0, 0.0],
        [0.0, c, -s],
        [0.0, s, c],
    ])


def _rotation_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([
        [c, 0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c],
    ])


def _rotation_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([
        [c, -s, 0.0],
        [s, c, 0.0],
        [0.0, 0.0, 1.0],
    ])


def _homogeneous(rotation, translation):
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def _quaternion_to_rotation(quaternion):
    """quaternion is (x, y, z, w), PyBullet's convention."""
    x, y, z, w = quaternion
    return np.array([
        [1 - 2 * (y**2 + z**2), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x**2 + z**2), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x**2 + y**2)],
    ])


def _joint_transform(index, angle):
    # URDF rpy is a fixed-axis (extrinsic) roll-then-pitch-then-yaw rotation,
    # which composes as Rz(yaw) @ Ry(pitch) @ Rx(roll).
    roll, pitch, yaw = _JOINT_ORIGIN_RPY[index]
    origin_rotation = _rotation_z(yaw) @ _rotation_y(pitch) @ _rotation_x(roll)
    origin_transform = _homogeneous(origin_rotation, _JOINT_ORIGIN_XYZ[index])
    joint_rotation = _homogeneous(_rotation_z(angle), np.zeros(3))
    return origin_transform @ joint_rotation


def _base_transform(base_pose):
    if base_pose is None:
        return np.eye(4)
    position, quaternion = base_pose
    return _homogeneous(_quaternion_to_rotation(quaternion), np.asarray(position, dtype=float))


def forward_kinematics(joint_angles, base_pose=None):
    """Compute the world-frame pose of every link in the iiwa's chain.

    Args:
        joint_angles: 7 joint angles in radians, ordered joint 1 -> joint 7.
        base_pose: optional (position, quaternion_xyzw) tuple in PyBullet's
            native format giving the world pose of the robot's base link.
            Defaults to identity (base at world origin, no rotation).

    Returns:
        A list of 7 4x4 homogeneous transforms (numpy arrays), one per link
        (lbr_iiwa_link_1 .. lbr_iiwa_link_7), mapping each link's local frame
        to world coordinates. The last entry is the end-effector pose.
    """
    joint_angles = np.asarray(joint_angles, dtype=float)

    transform = _base_transform(base_pose)
    link_transforms = []
    for index in range(NUM_JOINTS):
        transform = transform @ _joint_transform(index, joint_angles[index])
        link_transforms.append(transform)
    return link_transforms
