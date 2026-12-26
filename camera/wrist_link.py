"""Sends the tracked wrist to the robot program (robot/so101_wrist.py) on this same PC.

The two programs need different Python environments, so they talk through a local network
port. Nothing leaves the computer, and it doesn't matter which one starts first."""
import json
import socket

ADDRESS = ("127.0.0.1", 5005)    # the same in robot/so101_wrist.py


class WristSender:
    def __init__(self):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, move, roll, tracked, follow, mirror):
        """move = [right, up, forward] cm, roll = deg, follow = the clutch (space) is held,
        mirror = mirror mode instead of actual movement."""
        message = dict(move=[float(x) for x in move], roll=float(roll),
                       tracked=bool(tracked), follow=bool(follow), mirror=bool(mirror))
        try:
            self.socket.sendto(json.dumps(message).encode(), ADDRESS)
        except OSError:
            pass                                     # robot program not running: fine

    def close(self):
        self.socket.close()
