"""Measure whether the recorded camera is sufficiently stable for local trajectory comparisons."""

from math import isfinite
from pathlib import Path

import cv2
import numpy as np


class CameraStability:
    def __init__(self) -> None:
        self.previous = None
        self.samples = 0
        self.displacements = []

    def observe(self, frame, seconds: float) -> None:
        if seconds + 1e-9 < self.samples / 4:
            return
        self.samples += 1
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (320, 180))
        if self.previous is not None:
            points = cv2.goodFeaturesToTrack(self.previous, maxCorners=100, qualityLevel=0.02, minDistance=5)
            if points is not None and len(points) >= 15:
                following, status, _ = cv2.calcOpticalFlowPyrLK(self.previous, gray, points, None)
                if following is not None and status is not None:
                    good = status.reshape(-1) == 1
                    if good.sum() >= 15:
                        self.displacements.append(float(np.median(np.linalg.norm(following[good] - points[good], axis=2))))
        self.previous = gray

    def score(self) -> float | None:
        return float(np.quantile(self.displacements, 0.75)) if len(self.displacements) >= 3 else None


def measure_camera_motion(video: Path) -> float | None:
    capture = cv2.VideoCapture(str(video))
    stability = CameraStability()
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not isfinite(fps) or fps <= 0:
            return None
        frame_number = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            stability.observe(frame, frame_number / fps)
            frame_number += 1
    finally:
        capture.release()
    return stability.score()
