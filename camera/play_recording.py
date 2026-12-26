"""Plays a recording to the robot program as if you were moving live. No camera needed.

    python camera/play_recording.py camera/recordings/20261226-170734.csv
    python camera/play_recording.py camera/recordings/20261226-170734.csv --loop

Start robot/so101_wrist.py first, in another terminal. The clutch counts as held all the time.
"""
import argparse
import csv
import time

from wrist_link import WristSender


def number(cell):
    return float(cell) if cell else float("nan")     # empty cell = not seen


def play(rows, sender, mirror):
    t_first, t_start = float(rows[0]["t"]), time.perf_counter()
    for row in rows:
        wait = float(row["t"]) - t_first - (time.perf_counter() - t_start)
        if wait > 0:
            time.sleep(wait)
        move = [number(row["smooth_" + n]) for n in ("right", "up", "forward")]
        sender.send(move, number(row["smooth_roll"]), row["tracked"] == "1", True, mirror)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recording", help="a .csv file from camera/recordings")
    ap.add_argument("--loop", action="store_true", help="repeat until Ctrl+C")
    ap.add_argument("--mirror", action="store_true", help="mirror mode instead of actual movement")
    args = ap.parse_args()
    with open(args.recording, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("this recording is empty")
    sender = WristSender()
    print(f"playing {len(rows)} frames, {float(rows[-1]['t']) - float(rows[0]['t']):.0f} s (Ctrl+C stops)")
    try:
        play(rows, sender, args.mirror)
        while args.loop:
            play(rows, sender, args.mirror)
    except KeyboardInterrupt:
        pass
    finally:
        sender.close()
    print("done")


if __name__ == "__main__":
    main()
