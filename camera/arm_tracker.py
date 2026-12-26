"""Milestones 1-2: track one arm with a webcam: movement and wrist rotation. No robot code.

    C:\\Users\\PC\\robot-cam-venv\\Scripts\\python.exe camera/arm_tracker.py

Pick the camera and which arm to follow from the dropdowns.
Green = tracking. Orange = arm found, waiting for a steady view of the hand. Red LOST = the arm is
hidden or out of the picture, and the numbers hold their last value.

Hold SPACE (with this window selected) to move the robot program's target, see
robot/so101_wrist.py. Release it to freeze the target while you reposition your arm.

Mode: mirror = the robot moves like your mirror image, actual = your right is its right.

Record saves every frame, raw and smoothed, to camera/recordings/ (numbers only, no video).
measure_wobble.py reads those files.

Under the status, smoothed and from your point of view:
  right / up / distance  wrist position from the camera, cm. Distance comes from how big the
                         hand looks, right/up from where it is in the picture. The body
                         model's 3D guess wobbles more, so it only picks which hand to follow
  rotation               0 = palm down, or palm to the camera if the hand points up;
                         + = clockwise. Holds its last value while the hand is not seen

The camera and MediaPipe run in their own thread, so a slow camera never freezes the
window. Needs two model files in models/, from https://storage.googleapis.com/mediapipe-models/
  pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
  hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
"""
import csv
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import ttk

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageTk
from pygrabber.dshow_graph import FilterGraph

from camera_check import close_camera, open_camera, read_frame
from smoothing import ArmSignal
from wrist_link import WristSender

MODELS = Path(__file__).parent / "models"
RECORDINGS = Path(__file__).parent / "recordings"
JOINTS = {"left": (11, 13, 15), "right": (12, 14, 16)}      # pose: shoulder, elbow, wrist
HAND_WRIST, INDEX, MIDDLE, PINKY = 0, 5, 9, 17              # hand: wrist and knuckles
MIN_VISIBILITY = 0.6             # below this for any of the three joints = lost
MAX_HAND_GAP = 0.15              # hand must be this close to the arm's wrist (x picture width)
FOCAL = 600                      # camera focal length in pixels at 640 wide. Checked: 20 cm
                                 # reaches measured 19.6 cm (recording 20261226-175130)
GREEN = (0, 220, 0)              # BGR
ORANGE = (0, 160, 255)


@dataclass
class Arm:
    points: list                 # shoulder, elbow, wrist in pixels
    body: np.ndarray             # wrist from shoulder by the body model, cm: only recorded, to compare
    move: np.ndarray | None = None   # hand from camera, cm: right, up, forward. None = hand not seen
    knuckles: list | None = None # index and pinky knuckle in pixels, None = hand not seen
    roll: float | None = None    # wrist rotation, degrees


def make_landmarkers():
    # Read the files in Python: MediaPipe may not open \\wsl.localhost\ paths itself
    def base(name):
        return BaseOptions(model_asset_buffer=(MODELS / name).read_bytes())
    video = vision.RunningMode.VIDEO
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=base("pose_landmarker_full.task"), running_mode=video))
    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=base("hand_landmarker.task"), running_mode=video, num_hands=2))
    return pose, hands


def xyz(p):
    return np.array([p.x, p.y, p.z])


def wrist_roll(hand, side):
    """Rotation of the palm about the hand's own direction, degrees.

    hand = MediaPipe 3D hand points (x right in the picture, y down, z away from camera).
    Zero is palm down with the hand pointing at the camera. For any other direction that
    zero is carried along by the shortest turn, so pointing somewhere else is not counted
    as rotation. Range -130..230 (right) or -230..130 (left): the jump from one end to the
    other is where an arm can't turn to, so palm up is a steady 180 and never flips to -180. Only fails if the hand points straight away from the camera: None."""
    along = xyz(hand[MIDDLE]) - xyz(hand[HAND_WRIST])
    across = xyz(hand[INDEX]) - xyz(hand[PINKY])
    if side == "left":
        across = -across                             # mirrored hand, same zero
    length = np.linalg.norm(along)
    if length < 1e-6:
        return None
    along /= length
    start, zero = np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0])
    axis, c = np.cross(start, along), start @ along
    if 1 + c < 0.05:
        return None
    zero = zero + np.cross(axis, zero) + np.cross(axis, np.cross(axis, zero)) / (1 + c)
    roll = np.degrees(np.arctan2(along @ np.cross(zero, across), zero @ across))
    lowest = -130 if side == "right" else -230
    return float((roll - lowest) % 360 + lowest)


def hand_distance(flat, solid, w, h):
    """Camera to hand in cm: the further away, the smaller the hand looks.
    Compares the hand's 3D shape (metres) with the same points in the picture (pixels), so
    a tilted hand is not mistaken for a distant one."""
    real = np.array([[p.x, p.y] for p in solid])
    seen = np.array([[p.x * w, p.y * h] for p in flat])
    real, seen = real - real.mean(axis=0), seen - seen.mean(axis=0)
    pixels_per_metre = (real * seen).sum() / max((real ** 2).sum(), 1e-9)
    return 100 * FOCAL / pixels_per_metre if pixels_per_metre > 1 else np.nan


def find_arm(pose, hands, frame, t_ms, side):
    """Return an Arm, or None if the arm is lost."""
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    body = pose.detect_for_video(image, t_ms)
    if not body.pose_landmarks:
        return None
    h, w = frame.shape[:2]
    joints = [body.pose_landmarks[0][i] for i in JOINTS[side]]
    for p in joints:
        # MediaPipe also guesses joints outside the picture: don't trust those
        if p.visibility < MIN_VISIBILITY or not (0 <= p.x <= 1 and 0 <= p.y <= 1):
            return None

    def pixel(p):
        return int(p.x * w), int(p.y * h)

    shoulder, _, wrist = [xyz(body.pose_world_landmarks[0][i]) for i in JOINTS[side]]
    # you face the camera: your right is the picture's left, and y points down
    arm = Arm([pixel(p) for p in joints], -100 * (wrist - shoulder))

    # of the hands in view, take the one on the end of this arm
    found = hands.detect_for_video(image, t_ms)
    best = MAX_HAND_GAP * w
    for flat, solid in zip(found.hand_landmarks, found.hand_world_landmarks):
        gap = np.hypot(*np.subtract(pixel(flat[HAND_WRIST]), arm.points[2]))
        if gap < best:
            best = gap
            arm.knuckles = [pixel(flat[INDEX]), pixel(flat[PINKY])]
            arm.roll = wrist_roll(solid, side)
            distance = hand_distance(flat, solid, w, h)
            if np.isfinite(distance):
                x, y = flat[HAND_WRIST].x * w - w / 2, flat[HAND_WRIST].y * h - h / 2
                arm.move = np.array([-x * distance / FOCAL, -y * distance / FOCAL, -distance])
    return arm


def draw_arm(frame, arm):
    for a, b in zip(arm.points, arm.points[1:]):
        cv2.line(frame, a, b, GREEN, 4)
    for p in arm.points:
        cv2.circle(frame, p, 8, (255, 255, 255), -1)
        cv2.circle(frame, p, 8, GREEN, 2)
    if arm.knuckles:                                 # big dot = index finger side
        cv2.line(frame, *arm.knuckles, ORANGE, 4)
        cv2.circle(frame, arm.knuckles[0], 8, ORANGE, -1)


class Recording:
    """One CSV file, one row per camera frame. Empty cell = not seen."""

    def __init__(self):
        RECORDINGS.mkdir(exist_ok=True)
        self.path = RECORDINGS / time.strftime("%Y%m%d-%H%M%S.csv")
        self.file = open(self.path, "w", newline="")
        self.csv = csv.writer(self.file)
        names = ["right", "up", "forward", "roll"]
        self.csv.writerow(["t", "tracked"] + ["raw_" + n for n in names] + ["smooth_" + n for n in names]
                          + ["body_right", "body_up", "body_forward"])

    def add(self, t, arm, signal):
        raw = [*arm.move, np.nan if arm.roll is None else arm.roll] if arm and arm.move is not None else [np.nan] * 4
        body = arm.body if arm else [np.nan] * 3
        cells = ["" if np.isnan(x) else f"{x:.3f}" for x in [*raw, *signal.move, signal.roll, *body]]
        self.csv.writerow([f"{t:.4f}", int(signal.tracked)] + cells)

    def close(self):
        self.file.close()


class Tracker(threading.Thread):
    """Reads one camera and tracks the arm until stop() is called.
    self.latest = (picture, arm, tracked, numbers, fps); self.error = message if it failed.
    Set self.record True/False to start/stop a recording: only this thread touches the file."""

    def __init__(self, camera, side, mirror, previous=None):
        super().__init__(daemon=True)
        self.camera, self.side, self.previous = camera, side, previous
        self.latest, self.error = None, None
        self.record, self.recording = False, None
        self.follow = False                          # clutch: True while space is held
        self.mirror = mirror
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
            pose, hands = make_landmarkers()
            with pose, hands:
                self.loop(cap, pose, hands)
        except Exception as e:                       # show it in the window
            self.error = str(e)
        finally:
            if self.recording:
                self.recording.close()
            if cap is not None:
                close_camera(cap)

    def loop(self, cap, pose, hands):
        t_start = last = time.perf_counter()
        t_ms, fps, signal, sender = -1, 0.0, ArmSignal(), WristSender()
        while not self.stopping.is_set():
            frame = read_frame(cap)
            now = time.perf_counter()
            t_ms = max(t_ms + 1, int((now - t_start) * 1000))    # must always increase
            arm = find_arm(pose, hands, frame, t_ms, self.side)
            signal.update(arm.move if arm else None, arm.roll if arm else None, now - t_start)
            sender.send(signal.move, signal.roll, signal.tracked, self.follow, self.mirror)
            if self.record and not self.recording:
                self.recording = Recording()
            elif self.recording and not self.record:
                self.recording.close()
                self.recording = None
            if self.recording:
                self.recording.add(now - t_start, arm, signal)
            if arm:
                draw_arm(frame, arm)
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now
            # flip last: MediaPipe needs the real picture to tell left from right
            self.latest = (cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB), arm, signal.tracked,
                           (*signal.move, signal.roll), fps)


class App:
    def __init__(self, root):
        self.root, self.tracker, self.shown = root, None, None
        root.title("Arm tracker")
        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        self.names = FilterGraph().get_input_devices()       # same order as OpenCV's numbers
        ttk.Label(bar, text="Camera").pack(side="left")
        self.camera = ttk.Combobox(bar, values=self.names, state="readonly", width=24)
        self.camera.pack(side="left", padx=(4, 16))
        ttk.Label(bar, text="Arm").pack(side="left")
        self.side = ttk.Combobox(bar, values=list(JOINTS), state="readonly", width=6)
        self.side.set("right")
        self.side.pack(side="left", padx=4)
        ttk.Label(bar, text="Mode").pack(side="left", padx=(12, 0))
        self.mode = ttk.Combobox(bar, values=["mirror", "actual"], state="readonly", width=7)
        self.mode.set("mirror")
        self.mode.pack(side="left", padx=4)
        self.button = ttk.Button(bar, text="Record", command=self.toggle_record, takefocus=False)
        self.button.pack(side="right")
        self.status = tk.Label(root, font=("Segoe UI", 14, "bold"), wraplength=620)
        self.status.pack(fill="x")
        self.numbers = tk.Label(root, font=("Consolas", 12))
        self.numbers.pack(fill="x")
        self.video = tk.Label(root)
        self.video.pack()
        self.camera.bind("<<ComboboxSelected>>", self.restart)
        self.side.bind("<<ComboboxSelected>>", self.restart)
        self.mode.bind("<<ComboboxSelected>>", self.change_mode)
        root.bind("<KeyPress-space>", lambda e: self.clutch(True))
        root.bind("<KeyRelease-space>", lambda e: self.clutch(False))
        root.bind("<FocusOut>", lambda e: self.clutch(False))    # we would miss the key release
        root.protocol("WM_DELETE_WINDOW", self.close)
        if self.names:
            self.camera.current(0)
            self.restart()
            self.refresh()
        else:
            self.status.config(text="no cameras found", fg="red")
            self.button.config(state="disabled")

    def restart(self, _event=None):
        if self.tracker is not None:
            self.tracker.stop()
        self.status.config(text="opening camera...", fg="gray")
        self.button.config(text="Record")            # a new camera or arm ends the recording
        self.numbers.config(text="")
        self.video.config(image="")
        self.tracker = Tracker(self.camera.current(), self.side.get(),
                               self.mode.get() == "mirror", self.tracker)
        self.tracker.start()
        self.root.focus_set()                        # so space doesn't go to the dropdown

    def change_mode(self, _event=None):
        if self.tracker is not None:
            self.tracker.mirror = self.mode.get() == "mirror"
        self.root.focus_set()

    def clutch(self, held):
        if self.tracker is not None:
            self.tracker.follow = held

    def toggle_record(self):
        self.tracker.record = not self.tracker.record
        self.button.config(text="Stop" if self.tracker.record else "Record")

    def refresh(self):
        latest = self.tracker.latest
        if self.tracker.error:
            self.status.config(text=self.tracker.error, fg="red")
            self.numbers.config(text="")
            self.video.config(image="")
        elif latest is not None and latest is not self.shown:
            picture, arm, tracked, numbers, fps = self.shown = latest
            self.photo = ImageTk.PhotoImage(Image.fromarray(picture))    # keep a reference or Tk drops it
            self.video.config(image=self.photo)
            word, color = (("tracking", "green") if tracked else
                           ("finding hand", "orange") if arm else ("LOST, holding", "red"))
            self.status.config(text=f"{word}   {fps:.0f} fps   "
                                    f"{'MOVING ROBOT TARGET' if self.tracker.follow else 'hold space to move'}", fg=color)
            right, up, forward, roll = numbers
            right, up, distance, roll = ["  --" if np.isnan(x) else f"{x:+4.0f}" for x in (right, up, -forward, roll)]
            self.numbers.config(text=f"right {right}  up {up}  distance {distance} cm   rotation {roll} deg",
                                fg="black" if tracked else "gray")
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
