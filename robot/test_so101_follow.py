"""Tests for the sim arm following the sphere: safe, not too fast, and it gets there."""
from pathlib import Path

import numpy as np
import pytest

from so101_follow import ROLL, Follower, SagLog, advance, follow_recording, lock, make_arm, real_session
from so101_ik import READY
from so101_wrist import HEIGHT, REACH, SIDE, WristMap, zone_point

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
def test_reaches_the_whole_zone(arm, roll):
    follower = Follower(arm)
    for reach in np.linspace(*REACH, 3):
        for side in np.linspace(-SIDE, SIDE, 3):
            for height in np.linspace(*HEIGHT, 3):
                target = zone_point(reach, side, height)
                for _ in range(300):                 # 6 s to get to each point
                    q = follower.step(target, roll)
                assert np.linalg.norm(arm.fk(q) - target) < 0.01, f"reach {reach}, side {side}, height {height}"
                assert np.degrees(q[ROLL] - follower.home[ROLL]) == pytest.approx(roll, abs=1)


def test_unreachable_target_goes_close_and_stays_safe(arm):
    follower = Follower(arm)
    for _ in range(400):
        q = follower.step(np.array([0.60, 0.0, 0.20]), 0)
        assert not arm.check_pose(q)
    assert arm.fk(q)[0] > 0.35                       # stretched out towards it, not stuck


def test_releasing_the_clutch_stops_the_arm_at_once(arm):
    follower, wrist = Follower(arm), WristMap()
    wrist.update([0, 0, 0], 0, True)
    wrist.update([30, 15, 0], 60, True)
    for _ in range(10):
        moving = advance(follower, wrist, True).copy()
    assert np.linalg.norm(arm.fk(moving) - wrist.target) > 0.02         # still on its way
    wrist.update(None, None, False)
    for _ in range(50):
        assert np.array_equal(advance(follower, wrist, False), moving)
    wrist.update([-40, 0, 9], -90, True)                                # start again elsewhere
    assert np.abs(advance(follower, wrist, True) - moving).max() < np.radians(0.2)


def test_flat_ignores_depth_and_rotation():
    w = WristMap()
    start = w.target.copy()
    for forward, roll in ((-60, 0), (-40, 90), (-80, -90)):
        w.update(*lock([0, 0, forward], roll, True, False), True)
    assert w.target == pytest.approx(start)
    assert w.roll == 0


def test_no_roll_keeps_depth_but_not_rotation():
    w = WristMap()
    start = w.target.copy()
    w.update(*lock([0, 0, -60], 0, False, True), True)
    w.update(*lock([0, 0, -50], 90, False, True), True)      # 10 cm towards the camera
    assert w.target[0] > start[0] + 0.04 and w.target[1:] == pytest.approx(start[1:])
    assert w.roll == 0


def test_sag_is_only_measured_while_standing_still(arm):
    log, q, sag = SagLog(arm), Follower(arm).home, np.radians([0, 0, 4, 0, 0])
    for k in range(50):                                      # moving: must not count
        log.add(q + 0.001 * k, q)
    assert not log.rows
    for _ in range(50):
        log.add(q, q - sag)
    assert log.rows and np.allclose(np.array(log.rows)[:, 2:], [0, 0, 4, 0, 0])


class FakeArm:
    """Stands in for RealSO101: goes exactly where it is told, and notes every command."""
    def __init__(self, q):
        self.q, self.torque, self.commands = np.array(q), False, []

    def hold_here(self):
        self.torque = True

    def release(self):
        self.torque = False

    def read_q(self):
        return self.q.copy()

    def command_q(self, q):
        assert self.torque
        self.commands.append(np.array(q))
        self.q = np.array(q)
        return self.q


@pytest.mark.parametrize("end", [(REACH[0], -SIDE, HEIGHT[0]), (REACH[1], SIDE, HEIGHT[1]), (0.28, 0.0, HEIGHT[0])])
def test_real_session_goes_out_and_comes_home(arm, end, monkeypatch):
    """The complete real-arm run on a fake arm, ending the following at different places."""
    pytest.importorskip("lerobot")
    monkeypatch.setattr("time.sleep", lambda s: None)
    q_rest = np.radians([-4.3, -103.7, 96.5, -99.7, -16.0])             # the real arm's rest pose
    leave = arm.plan_joints(READY, q_rest, leaving_rest=True)
    follower, real = Follower(arm), FakeArm(q_rest)

    def do_follow():
        for _ in range(300):
            real.command_q(follower.step(zone_point(*end), 0))
    real_session(follower, real, q_rest, leave, do_follow)

    assert real.q == pytest.approx(q_rest) and not real.torque
    steps = np.abs(np.diff([q_rest, *real.commands], axis=0))
    assert steps.max() <= arm.lim.max_vel * arm.lim.dt * 1.05           # never a jump
    n = len(leave.traj)                                                 # leaving and entering rest is checked
    assert not any(arm.check_pose(q) for q in real.commands[n:-n])      # by plan_joints(leaving_rest=True)
