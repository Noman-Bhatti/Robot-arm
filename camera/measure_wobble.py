"""How much does the tracking wobble? Raw against smoothed.

First record about 10 seconds with your arm held STILL in arm_tracker.py, then:

    C:\\Users\\PC\\robot-cam-venv\\Scripts\\python.exe camera/measure_wobble.py               newest recording
    C:\\Users\\PC\\robot-cam-venv\\Scripts\\python.exe camera/measure_wobble.py file.csv      a given one

typical = standard deviation, range = biggest minus smallest value.
"""
import sys
from pathlib import Path

import numpy as np

RECORDINGS = Path(__file__).parent / "recordings"
NAMES = ["right", "up", "forward", "roll"]


def main():
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        files = sorted(RECORDINGS.glob("*.csv"))     # names are dates: last = newest
        if not files:
            sys.exit("no recordings yet: press Record in arm_tracker.py first")
        path = files[-1]
    data = np.atleast_1d(np.genfromtxt(path, delimiter=",", names=True))
    good = data[data["tracked"] == 1]
    if len(good) < 30:
        sys.exit(f"{path.name}: only {len(good)} tracked frames, record at least 5 seconds")

    seconds = data["t"][-1] - data["t"][0]
    print(f"{path.name}: {seconds:.1f} s, {(len(data) - 1) / seconds:.1f} fps, "
          f"tracked {100 * len(good) / len(data):.0f}% of frames")
    print(f"{'':10s}{'raw typical':>14s}{'raw range':>12s}{'smooth typical':>17s}{'smooth range':>15s}")
    for name in NAMES:
        cells = []
        for kind in ("raw", "smooth"):
            x = good[f"{kind}_{name}"]
            x = x[~np.isnan(x)]
            if name == "roll":
                x = np.unwrap(x, period=360)
            cells += [x.std(), np.ptp(x)] if len(x) else [np.nan, np.nan]
        unit = "deg" if name == "roll" else "cm"
        print(f"{name:10s}{cells[0]:14.2f}{cells[1]:12.2f}{cells[2]:17.2f}{cells[3]:15.2f}  {unit}")


if __name__ == "__main__":
    main()
