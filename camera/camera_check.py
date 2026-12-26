"""Webcam check: is the camera working, and how fast is it? No robot, no MediaPipe.

Run it with the camera environment, in Windows (WSL2 can't normally see webcams):

    C:\\Users\\PC\\robot-cam-venv\\Scripts\\python.exe camera/camera_check.py               live window, q to quit
    C:\\Users\\PC\\robot-cam-venv\\Scripts\\python.exe camera/camera_check.py --no-window   just print the numbers
    ... --camera 1                                                                   try another camera

Virtual cameras (NVIDIA Broadcast, Elgato) have numbers too, and can show a still
placeholder picture: check in the window that you see yourself moving.
"""
import argparse
import os
import time

import cv2

WIDTH, HEIGHT = 640, 480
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
    return cap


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
    args = ap.parse_args()
    cap = open_camera(args.camera)
    try:
        measure(cap) if args.no_window else show(cap)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
