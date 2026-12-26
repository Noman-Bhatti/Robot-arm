"""Webcam check: is the camera working, and how fast is it? No robot, no MediaPipe.

Run it with the camera environment, in Windows (WSL2 can't normally see webcams):

    C:\\Users\\PC\\robot-cam-venv\\Scripts\\python.exe camera/camera_check.py               live window, q to quit
    C:\\Users\\PC\\robot-cam-venv\\Scripts\\python.exe camera/camera_check.py --no-window   just print the numbers
    ... --camera 1                                                                   try another camera
    ... --fps-test                                  try formats and exposures, about 30 seconds

Virtual cameras (NVIDIA Broadcast, Elgato) have numbers too, and can show a still
placeholder picture: check in the window that you see yourself moving.
"""
import argparse
import os
import time

import cv2

WIDTH, HEIGHT = 640, 480
EXPOSURE = -5                    # 1/32 s: 30 fps. Auto exposure dropped the Brio 100 to 15 fps
                                 # (see --fps-test). None = auto, -6 = darker but less blur
N_FRAMES = 60                    # frames timed by --no-window
WARMUP = 15                      # first frames are slow and dark, ignore them


def open_camera(index=0):
    # DirectShow opens much faster than the default backend on Windows
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    if not cap.isOpened():
        raise RuntimeError(f"can't open camera {index}. Check: Windows Settings > Privacy & security > "
                           "Camera (Python must be On), other apps using the camera, or try --camera 1")
    if EXPOSURE is not None:
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)
        cap.set(cv2.CAP_PROP_EXPOSURE, EXPOSURE)
    return cap


def close_camera(cap):
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)           # the camera remembers it: don't leave video calls dark
    cap.release()


def read_frame(cap):
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("camera opened but gave no picture")
    return frame


def measure(cap):
    for _ in range(WARMUP):
        read_frame(cap)
    t0 = time.perf_counter()
    for _ in range(N_FRAMES):
        frame = read_frame(cap)
    fps = N_FRAMES / (time.perf_counter() - t0)
    h, w = frame.shape[:2]
    print(f"{w}x{h}, {fps:.1f} fps, brightness {frame.mean():.0f}/255 (near 0 = covered or too dark)")


def fps_test(index):
    """Which setting makes the camera faster? Exposure is in powers of 2: -5 = 1/32 s,
    -6 = 1/64 s. Shorter = darker but less blur. Leaves the camera on auto exposure."""
    print(f"{'format':10s}{'exposure':>10s}{'fps':>8s}{'brightness':>12s}")
    for mjpg in (False, True):
        for exposure in (None, -5, -6, -7):
            cap = open_camera(index)
            try:
                if mjpg:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
                    cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1 if exposure is None else 0)
                if exposure is not None:
                    cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
                for _ in range(WARMUP):
                    read_frame(cap)
                t0 = time.perf_counter()
                for _ in range(30):
                    frame = read_frame(cap)
                fps = 30 / (time.perf_counter() - t0)
                print(f"{'MJPG' if mjpg else 'default':10s}{'auto' if exposure is None else exposure:>10}"
                      f"{fps:8.1f}{frame.mean():12.0f}", flush=True)
            finally:
                close_camera(cap)


def show(cap):
    print("press q in the window to quit")
    fps, last = 0.0, time.perf_counter()
    while True:
        frame = cv2.flip(read_frame(cap), 1)         # mirror image, feels natural
        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
        last = now
        cv2.putText(frame, f"{fps:.0f} fps", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("camera check", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    ap.add_argument("--no-window", action="store_true", help="print size, fps and brightness, then exit")
    ap.add_argument("--fps-test", action="store_true", help="compare formats and exposures")
    args = ap.parse_args()
    if args.fps_test:
        return fps_test(args.camera)
    cap = open_camera(args.camera)
    try:
        measure(cap) if args.no_window else show(cap)
    finally:
        close_camera(cap)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
