"""Tests for the wrist -> robot mapping: directions, no jumps, and the safe box."""
import csv
from pathlib import Path

import numpy as np
import pytest

from so101_ik import READY, SO101
from so101_wrist import BOX_HI, BOX_LO, CENTER, DEADBAND, ROLL_LIMIT, SCALE, WristMap

RECORDINGS = sorted((Path(__file__).parent.parent / "camera/recordings").glob("*.csv"))


def in_box(p):
    return np.all(p >= BOX_LO - 1e-9) and np.all(p <= BOX_HI + 1e-9)


@pytest.mark.parametrize("move, axis, sign", [
    ([10, 0, 0], 1, -1),         # your right   -> robot's right (minus y)
    ([0, 10, 0], 2, +1),         # your up      -> up
    ([0, 0, 10], 0, +1),         # your forward -> robot's forward
])
def test_directions_and_scale(move, axis, sign):
    w = WristMap()
    w.update([0, 0, 0], 0, True)
    w.update(move, 0, True)
    expected = np.zeros(3)
    expected[axis] = sign * (0.10 * SCALE - DEADBAND)
    assert w.target - CENTER == pytest.approx(expected)


def test_mirror_swaps_left_right_and_rotation_only():
    actual, mirror = WristMap(), WristMap()
    for move, roll in (([0, 0, 0], 0), ([6, 8, 4], 30)):
        actual.update(move, roll, True, mirror=False)
        mirror.update(move, roll, True, mirror=True)
    assert mirror.target - CENTER == pytest.approx((actual.target - CENTER) * [1, -1, 1])
    assert mirror.roll == pytest.approx(-actual.roll)


def test_changing_mode_does_not_jump():
    w = WristMap()
    w.update([0, 0, 0], 0, True, mirror=False)
    w.update([10, 0, 0], 30, True, mirror=False)
    target, roll = w.target.copy(), w.roll
    w.update([10, 0, 0], 30, True, mirror=True)
    assert w.target == pytest.approx(target)
    assert w.roll == roll


def test_no_jump_when_clutch_is_pressed_again():
    w = WristMap()
    w.update([0, 0, 0], 0, True)
    w.update([8, 0, 0], 20, True)
    target, roll = w.target.copy(), w.roll
    w.update(None, None, False)
    w.update([-30, 20, 5], -90, True)                # hand is somewhere else now
    assert w.target == pytest.approx(target)
    assert w.roll == roll


def test_small_drift_is_ignored():
    w = WristMap()
    w.update([0, 0, 0], 0, True)
    w.update([0.9, 0, 0], 0, True)                   # 4.5 mm on the robot
    assert w.target == pytest.approx(CENTER)


def test_wild_rotation_readings_do_not_add_up():
    w = WristMap()
    for roll in [0, 200, 90, -120] * 20 + [0]:
        w.update([0, 0, 0], roll, True)
        assert abs(w.roll) <= ROLL_LIMIT
    assert w.roll == pytest.approx(0)                # hand is back where it began, so is the robot


@pytest.mark.parametrize("path", RECORDINGS, ids=lambda p: p.name)
def test_recordings_stay_in_the_box(path):
    w = WristMap()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            move = [float(row["smooth_" + n] or "nan") for n in ("right", "up", "forward")]
            w.update(move, float(row["smooth_roll"] or "nan"), row["tracked"] == "1")
            assert in_box(w.target)                  # NaN would fail here too


def test_arm_can_safely_reach_the_whole_box():
    arm = SO101()
    middle = arm.plan(CENTER, READY)
    assert middle.ok, middle.problems
    failed = []
    for x in np.linspace(BOX_LO[0], BOX_HI[0], 4):
        for y in np.linspace(BOX_LO[1], BOX_HI[1], 5):
            for z in np.linspace(BOX_LO[2], BOX_HI[2], 4):
                plan = arm.plan([x, y, z], middle.q_goal, n_random_seeds=0, tol=2e-3)
                if not plan.ok:
                    failed.append(f"({x:.2f}, {y:.2f}, {z:.2f}): {plan.problems[-1]}")
    assert not failed, f"{len(failed)} of 80 points:\n" + "\n".join(failed)
