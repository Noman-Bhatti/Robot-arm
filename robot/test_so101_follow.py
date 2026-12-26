"""Tests for the sim arm following the sphere: safe, not too fast, and it gets there."""
from pathlib import Path

import numpy as np
import pytest

from so101_follow import ROLL, Follower, follow_recording, make_arm
from so101_wrist import BOX_HI, BOX_LO

RECORDING = Path(__file__).parent.parent / "camera/recordings/20261226-180947.csv"


@pytest.fixture(scope="module")
def arm():
    return make_arm(60)


@pytest.fixture(scope="module")
def run(arm):
    return follow_recording(arm, RECORDING)


def test_every_pose_is_safe(arm, run):
    poses = run[2]
    unsafe = [k for k, q in enumerate(poses) if arm.check_pose(q)]
    assert not unsafe


def test_never_faster_than_the_limit(arm, run):
    speed = np.abs(np.diff(run[2], axis=0)) / arm.lim.dt
    assert speed.max() <= arm.lim.max_vel + 1e-9


def test_same_recording_gives_the_same_motion(arm, run):
    assert np.array_equal(run[2], follow_recording(arm, RECORDING)[2])


@pytest.mark.parametrize("roll", [0, 90, -90])
def test_reaches_the_corners_of_the_box(arm, roll):
    follower = Follower(arm)
    for x in (BOX_LO[0], BOX_HI[0]):
        for y in (BOX_LO[1], BOX_HI[1]):
            for z in (BOX_LO[2], BOX_HI[2]):
                for _ in range(400):                 # 8 s to get to each corner
                    q = follower.step(np.array([x, y, z]), roll)
                assert np.linalg.norm(arm.fk(q) - [x, y, z]) < 0.01, f"corner {x, y, z}"
                assert np.degrees(q[ROLL] - follower.home[ROLL]) == pytest.approx(roll, abs=1)


def test_unreachable_target_goes_close_and_stays_safe(arm):
    follower = Follower(arm)
    for _ in range(400):
        q = follower.step(np.array([0.60, 0.0, 0.20]), 0)
        assert not arm.check_pose(q)
    assert arm.fk(q)[0] > 0.35                       # stretched out towards it, not stuck
