"""Turns the raw, jumpy tracking numbers into a signal a robot could follow.

  * spikes: a single wild reading is dropped, by using the middle one (median) of the last few.
  * smoothing: strong when the arm is still (no shaking), light when it moves fast (little
    delay). This is the "One Euro" filter, made for this kind of tracking.
  * holding: when the hand is not seen, the output freezes at once. A gap shorter than
    MAX_GAP is just bridged; after a longer one it needs GOOD_FRAMES good frames in a row.

Tuning: arm still but numbers shake  -> lower MIN_CUTOFF
        numbers lag behind the arm   -> raise the SPEED_GAIN
        single wild jumps get through -> raise the MEDIAN (odd number; adds delay)
"""
from collections import deque

import numpy as np

GOOD_FRAMES = 10                 # about 1/3 s at 30 fps
MAX_GAP = 0.25                   # s
MOVE_MEDIAN = 3                  # frames, adds about 1 frame of delay
ROLL_MEDIAN = 5                  # rotation has more spikes; adds about 2 frames
MIN_CUTOFF = 1.0                 # Hz, smoothing when still (lower = smoother, slower)
MOVE_SPEED_GAIN = 0.08           # how quickly smoothing eases off with speed in cm/s
ROLL_SPEED_GAIN = 0.04           # the same for deg/s


class OneEuro:
    def __init__(self, speed_gain, median, min_cutoff=MIN_CUTOFF, speed_cutoff=1.0):
        self.recent = deque(maxlen=median)
        self.speed_gain, self.min_cutoff, self.speed_cutoff = speed_gain, min_cutoff, speed_cutoff
        self.x = None

    def reset(self):
        self.x = None
        self.recent.clear()

    @staticmethod
    def weight(cutoff, dt):
        """How much of the new value to take, 0-1, for a low-pass filter at cutoff Hz."""
        return 1 / (1 + 1 / (2 * np.pi * cutoff * dt))

    def __call__(self, x, t):
        self.recent.append(np.asarray(x, float))
        x = np.median(self.recent, axis=0)
        if self.x is None:
            self.x, self.speed, self.t = x, np.zeros_like(x), t
            return self.x
        dt = max(t - self.t, 1e-3)
        self.t = t
        speed = (x - self.x) / dt
        self.speed = self.speed + self.weight(self.speed_cutoff, dt) * (speed - self.speed)
        cutoff = self.min_cutoff + self.speed_gain * np.abs(self.speed)
        self.x = self.x + self.weight(cutoff, dt) * (x - self.x)
        return self.x


class ArmSignal:
    """Feed update() every frame. self.move (cm), self.roll (deg) and self.tracked are safe
    to follow: they hold their last good value while tracked is False (NaN until the first)."""

    def __init__(self):
        self.move_filter = OneEuro(MOVE_SPEED_GAIN, MOVE_MEDIAN)
        self.roll_filter = OneEuro(ROLL_SPEED_GAIN, ROLL_MEDIAN)
        self.move, self.roll = np.full(3, np.nan), np.nan
        self.tracked, self.good, self.last_seen = False, 0, -np.inf

    def update(self, move, roll, t):
        """move = None if the hand is not seen, roll = None if only its rotation is unknown."""
        if move is None:
            if not self.tracked or t - self.last_seen > MAX_GAP:
                self.tracked, self.good = False, 0
            return
        if self.good == 0:                           # just found again: forget the old position
            self.move_filter.reset()
            self.roll_filter.reset()
        self.good += 1
        self.last_seen = t
        self.tracked = self.good >= GOOD_FRAMES
        move = self.move_filter(move, t)
        if roll is not None:
            roll = self.roll_filter(roll, t)
        if self.tracked:
            self.move = move
            if roll is not None:
                self.roll = float(roll)
