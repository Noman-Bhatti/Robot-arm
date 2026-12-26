"""Verifies kinematics.forward_kinematics against PyBullet's own FK for the
same kuka_iiwa/model.urdf, across the all-zero config plus random configs
sampled within the URDF's joint limits."""

import numpy as np
import pybullet as p
import pybullet_data
import pytest

from kinematics import JOINT_LIMITS, NUM_JOINTS, forward_kinematics

TOLERANCE = 1e-6
NUM_RANDOM_CONFIGS = 20
RANDOM_SEED = 0


def _random_configs(n, seed):
    rng = np.random.default_rng(seed)
    lower, upper = JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1]
    return rng.uniform(lower, upper, size=(n, NUM_JOINTS))


CONFIGS = np.vstack([
    np.zeros((1, NUM_JOINTS)),
    _random_configs(NUM_RANDOM_CONFIGS, RANDOM_SEED),
])


@pytest.fixture(scope="module")
def robot():
    client = p.connect(p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    body_id = p.loadURDF("kuka_iiwa/model.urdf", basePosition=[0, 0, 0], useFixedBase=True)
    yield body_id
    p.disconnect(client)


def _pybullet_link_pose(body_id, link_index):
    # Indices 4/5 are the URDF joint/link origin frame (worldLinkFrame*),
    # not indices 0/1 which are the link's inertial/center-of-mass frame.
    state = p.getLinkState(body_id, link_index, computeForwardKinematics=True)
    position = np.array(state[4])
    rotation = np.array(p.getMatrixFromQuaternion(state[5])).reshape(3, 3)
    return position, rotation


@pytest.mark.parametrize("joint_angles", CONFIGS)
def test_forward_kinematics_matches_pybullet(robot, joint_angles):
    for joint_index in range(NUM_JOINTS):
        p.resetJointState(robot, joint_index, joint_angles[joint_index])

    transforms = forward_kinematics(joint_angles)

    for link_index in range(NUM_JOINTS):
        expected_position, expected_rotation = _pybullet_link_pose(robot, link_index)
        computed_position = transforms[link_index][:3, 3]
        computed_rotation = transforms[link_index][:3, :3]

        assert np.allclose(computed_position, expected_position, atol=TOLERANCE)
        assert np.allclose(computed_rotation, expected_rotation, atol=TOLERANCE)
