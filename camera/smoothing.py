"""Turns the raw, jumpy tracking numbers into a signal a robot could follow.

  * smoothing: strong when the arm is still (no shaking), light when it moves fast (little
    delay). This is the "One Euro" filter, made for this kind of tracking.
  * holding: when the arm is lost, the output freezes at once, and only follows again
    after GOOD_FRAMES good frames in a row.

Tuning: arm still but numbers shake  -> lower MIN_CUTOFF
        numbers lag behind the arm   -> raise the SPEED_GAIN
"""
import numpy as np

GOOD_FRAMES = 5                  # about 1/3 s at 15 fps
MIN_CUTOFF = 1.0                 # Hz, smoothing when still (lower = smoother, slower)
MOVE_SPEED_GAIN = 0.08           # how quickly smoothing eases off with speed in cm/s
ROLL_SPEED_GAIN = 0.04           # the same for deg/s


class OneEuro:
    def __init__(self, speed_gain, min_cutoff=MIN_CUTOFF, speed_cutoff=1.0):
        self.speed_gain, self.min_cutoff, self.speed_cutoff = speed_gain, min_cutoff, speed_cutoff
        self.x = None

    def reset(self):
        self.x = None

    @staticmethod
    def weight(cutoff, dt):
        """How much of the new value to take, 0-1, for a low-pass filter at cutoff Hz."""
        return 1 / (1 + 1 / (2 * np.pi * cutoff * dt))

    def __call__(self, x, t):
        x = np.asarray(x, float)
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


def wrap(deg):
    """Any angle -> the same angle in -180..180."""
    return (deg + 180) % 360 - 180


class ArmSignal:
    """Feed update() every frame. self.move (cm), self.roll (deg) and self.tracked are safe
    to follow: they hold their last good value while tracked is False (NaN until the first)."""

    def __init__(self):
        self.move_filter, self.roll_filter = OneEuro(MOVE_SPEED_GAIN), OneEuro(ROLL_SPEED_GAIN)
        self.move, self.roll = np.full(3, np.nan), np.nan
        self.tracked, self.good = False, 0

    def update(self, move, roll, t):
        """move = None if the arm is lost, roll = None if only the hand is not seen."""
        if move is None:
            self.tracked, self.good = False, 0
            return
        if self.good == 0:                           # just found again: forget the old arm
            self.move_filter.reset()
            self.roll_filter.reset()
        self.good += 1
        self.tracked = self.good >= GOOD_FRAMES
        move = self.move_filter(move, t)
        if roll is not None:
            last = self.roll_filter.x
            if last is not None:                     # +179 -> -179 is 2 degrees, not 358
                roll = last + wrap(roll - last)
            roll = self.roll_filter(roll, t)
        if self.tracked:
            self.move = move
            if roll is not None:
                self.roll = float(wrap(roll))
