"""Drawing helpers: boxes, labels with tracking IDs, trails and a status bar."""
from collections import deque

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
# Dark, saturated colors (BGR) so white text is readable on every one of them.
PALETTE = [
    (180, 90, 20), (60, 140, 40), (40, 60, 200), (150, 50, 150), (30, 130, 190),
    (120, 120, 20), (90, 40, 170), (20, 100, 130), (160, 70, 70), (50, 110, 80),
]


def color_for(track_id):
    return PALETTE[int(track_id) % len(PALETTE)]


def label_text(names, cls, track_id, score):
    name = names.get(int(cls), "object") if names else "object"
    return f"{name} #{int(track_id)}  {score:.0%}"


def draw_tracks(frame, tracks, names):
    """Draw every tracked box with its label. `tracks` rows: x1, y1, x2, y2, id, score, class."""
    for x1, y1, x2, y2, track_id, score, cls in tracks:
        x1, y1, x2, y2 = (int(round(v)) for v in (x1, y1, x2, y2))
        color = color_for(track_id)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = label_text(names, cls, track_id, score)
        (tw, th), base = cv2.getTextSize(text, FONT, 0.55, 1)
        top = max(y1 - th - base - 6, 0)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 8, top + th + base + 6), color, -1)
        cv2.putText(frame, text, (x1 + 4, top + th + 2), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


class TrailDrawer:
    """Remembers where each ID has been and draws a fading line behind it."""

    def __init__(self, max_len=30, forget_after=15):
        self.max_len = max_len
        self.forget_after = forget_after
        self.points = {}
        self.last_seen = {}
        self.frame = 0

    def update(self, tracks):
        self.frame += 1
        for x1, y1, x2, y2, track_id, _score, _cls in tracks:
            tid = int(track_id)
            self.points.setdefault(tid, deque(maxlen=self.max_len)).append(
                (int((x1 + x2) / 2), int(y2)))  # bottom-center of the box
            self.last_seen[tid] = self.frame
        for tid in [t for t, seen in self.last_seen.items() if self.frame - seen > self.forget_after]:
            self.points.pop(tid, None)
            self.last_seen.pop(tid, None)

    def draw(self, frame):
        for tid, pts in self.points.items():
            color = color_for(tid)
            pts = list(pts)
            for i in range(1, len(pts)):
                thickness = max(1, int(3 * i / len(pts)))
                cv2.line(frame, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)
        return frame


def draw_status(frame, fps, count):
    text = f"FPS {fps:.1f}   Objects {count}"
    (tw, th), base = cv2.getTextSize(text, FONT, 0.6, 1)
    cv2.rectangle(frame, (8, 8), (8 + tw + 16, 8 + th + base + 12), (30, 30, 30), -1)
    cv2.putText(frame, text, (16, 8 + th + 5), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return frame
