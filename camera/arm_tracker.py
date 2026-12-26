"""Milestone 1: pick a camera, see your shoulder, elbow and wrist tracked. No robot code.

    C:\\Users\\PC\\robot-cam-venv\\Scripts\\python.exe camera/arm_tracker.py

Pick the camera and which arm to follow from the dropdowns.
Green = tracking. Red LOST = the arm is hidden or out of the picture.

The camera and MediaPipe run in their own thread, so a slow camera never freezes the
window. Needs models/pose_landmarker_full.task, from:
https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
"""
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageTk
from pygrabber.dshow_graph import FilterGraph

from camera_check import open_camera, read_frame

MODEL = Path(__file__).parent / "models/pose_landmarker_full.task"
JOINTS = {"left": (11, 13, 15), "right": (12, 14, 16)}      # shoulder, elbow, wrist
MIN_VISIBILITY = 0.6             # below this for any of the three joints = lost
GREEN = (0, 220, 0)              # BGR


def make_landmarker():
    # Read the file in Python: MediaPipe may not open \\wsl.localhost\ paths itself
    return vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=MODEL.read_bytes()),
        running_mode=vision.RunningMode.VIDEO))


def find_arm(landmarker, frame, t_ms, side):
    """Return [shoulder, elbow, wrist] as pixels, or None if the arm is lost."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), t_ms)
    if not result.pose_landmarks:
        return None
    h, w = frame.shape[:2]
    points = [result.pose_landmarks[0][i] for i in JOINTS[side]]
    for p in points:
        # MediaPipe also guesses joints outside the picture: don't trust those
        if p.visibility < MIN_VISIBILITY or not (0 <= p.x <= 1 and 0 <= p.y <= 1):
            return None
    return [(int(p.x * w), int(p.y * h)) for p in points]


def draw_arm(frame, arm):
    for a, b in zip(arm, arm[1:]):
        cv2.line(frame, a, b, GREEN, 4)
    for p in arm:
        cv2.circle(frame, p, 8, (255, 255, 255), -1)
        cv2.circle(frame, p, 8, GREEN, 2)


class Tracker(threading.Thread):
    """Reads one camera and tracks the arm until stop() is called.
    self.latest = (picture, tracked, fps); self.error = message if it failed."""

    def __init__(self, camera, side, previous=None):
        super().__init__(daemon=True)
        self.camera, self.side, self.previous = camera, side, previous
        self.latest, self.error = None, None
        self.stopping = threading.Event()

    def stop(self):
        self.stopping.set()

    def run(self):
        if self.previous is not None:
            self.previous.join()                     # it must let go of the camera first
            self.previous = None
        if self.stopping.is_set():
            return
        cap = None
        try:
            cap = open_camera(self.camera)
            with make_landmarker() as landmarker:
                self.loop(cap, landmarker)
        except Exception as e:                       # show it in the window
            self.error = str(e)
        finally:
            if cap is not None:
                cap.release()

    def loop(self, cap, landmarker):
        t_start = last = time.perf_counter()
        t_ms, fps = -1, 0.0
        while not self.stopping.is_set():
            frame = read_frame(cap)
            now = time.perf_counter()
            t_ms = max(t_ms + 1, int((now - t_start) * 1000))    # must always increase
            arm = find_arm(landmarker, frame, t_ms, self.side)
            if arm:
                draw_arm(frame, arm)
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now
            # flip last: MediaPipe needs the real picture to tell left from right
            self.latest = (cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB), arm is not None, fps)


class App:
    def __init__(self, root):
        self.root, self.tracker, self.shown = root, None, None
        root.title("Arm tracker")
        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        self.names = FilterGraph().get_input_devices()       # same order as OpenCV's numbers
        ttk.Label(bar, text="Camera").pack(side="left")
        self.camera = ttk.Combobox(bar, values=self.names, state="readonly", width=32)
        self.camera.pack(side="left", padx=(4, 16))
        ttk.Label(bar, text="Arm").pack(side="left")
        self.side = ttk.Combobox(bar, values=list(JOINTS), state="readonly", width=6)
        self.side.set("right")
        self.side.pack(side="left", padx=4)
        self.status = tk.Label(root, font=("Segoe UI", 14, "bold"), wraplength=620)
        self.status.pack(fill="x")
        self.video = tk.Label(root)
        self.video.pack()
        self.camera.bind("<<ComboboxSelected>>", self.restart)
        self.side.bind("<<ComboboxSelected>>", self.restart)
        root.protocol("WM_DELETE_WINDOW", self.close)
        if self.names:
            self.camera.current(0)
            self.restart()
            self.refresh()
        else:
            self.status.config(text="no cameras found", fg="red")

    def restart(self, _event=None):
        if self.tracker is not None:
            self.tracker.stop()
        self.status.config(text="opening camera...", fg="gray")
        self.video.config(image="")
        self.tracker = Tracker(self.camera.current(), self.side.get(), self.tracker)
        self.tracker.start()

    def refresh(self):
        latest = self.tracker.latest
        if self.tracker.error:
            self.status.config(text=self.tracker.error, fg="red")
            self.video.config(image="")
        elif latest is not None and latest is not self.shown:
            picture, tracked, fps = self.shown = latest
            self.photo = ImageTk.PhotoImage(Image.fromarray(picture))    # keep a reference or Tk drops it
            self.video.config(image=self.photo)
            self.status.config(text=f"{'tracking' if tracked else 'LOST'}   {fps:.0f} fps",
                               fg="green" if tracked else "red")
        self.root.after(15, self.refresh)

    def close(self):
        if self.tracker is not None:
            self.tracker.stop()
            self.tracker.join(timeout=3)
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
