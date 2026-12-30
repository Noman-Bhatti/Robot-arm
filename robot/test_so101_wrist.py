"""Tests for the wrist -> robot mapping: directions, no jumps, and the safe zone."""
import csv
from pathlib import Path

import numpy as np
import pytest

from so101_wrist import (CENTER, DEADBAND, HEIGHT, REACH, ROLL_LIMIT, SCALE, SHOULDER, SIDE, WristMap,
                         clamp, zone_point)

RECORDINGS = sorted((Path(__file__).parent.parent / "camera/recordings").glob("*.csv"))


def in_zone(p):
    x, y = p[:2] - SHOULDER
    return (REACH[0] - 1e-9 <= np.hypot(x, y) <= REACH[1] + 1e-9 and abs(np.arctan2(y, x)) <= SIDE + 1e-9
            and HEIGHT[0] - 1e-9 <= p[2] <= HEIGHT[1] + 1e-9)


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
    w.update([0.8, 0, 0], 0, True)                   # 4.8 mm on the robot
    assert w.target == pytest.approx(CENTER)


def test_wild_rotation_readings_do_not_add_up():
    w = WristMap()
    for roll in [0, 200, 90, -120] * 20 + [0]:
        w.update([0, 0, 0], roll, True)
        assert abs(w.roll) <= ROLL_LIMIT
    assert w.roll == pytest.approx(0)                # hand is back where it began, so is the robot


@pytest.mark.parametrize("path", RECORDINGS, ids=lambda p: p.name)
def test_recordings_stay_in_the_zone(path):
    w = WristMap()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            move = [float(row["smooth_" + n] or "nan") for n in ("right", "up", "forward")]
            w.update(move, float(row["smooth_roll"] or "nan"), row["tracked"] == "1")
            assert in_zone(w.target)                 # NaN would fail here too


def test_clamp_keeps_inside_points_and_moves_outside_ones_in():
    for reach in np.linspace(*REACH, 5):
        for side in np.linspace(-SIDE, SIDE, 5):
            p = zone_point(reach, side, 0.2)
            assert clamp(p) == pytest.approx(p)
    for p in np.random.default_rng(0).uniform(-1, 1, size=(500, 3)):
        assert in_zone(clamp(p))


def test_clamp_has_no_sudden_jumps():
    # sweep sideways right past the shoulder, where the angle could flip
    for x in (-0.1, 0.0, 0.05, 0.1):
        path = np.array([clamp(np.array([x, y, 0.2])) for y in np.linspace(-0.3, 0.3, 601)])
        assert np.linalg.norm(np.diff(path, axis=0), axis=1).max() < 0.005      # for 1 mm steps
