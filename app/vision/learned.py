from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, isfinite
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from app.vision.video import YoloByteTracker
from app.vision.verification import Track

SAMPLE_FPS = 5
WINDOW_STEPS = 10
FEATURE_COUNT = 20


class MotionFeatures:
    def __init__(self) -> None:
        self.previous = {}
        self.previous_speeds = {}
        self.previous_gray = None
        self.previous_time = None

    def update(self, frame, tracks, seconds: float) -> np.ndarray:
        height, width = frame.shape[:2]
        boxes = np.asarray([track.box for track in tracks], dtype=np.float32).reshape(-1, 4)
        boxes /= np.array([width, height, width, height], dtype=np.float32)
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        sizes = boxes[:, 2:] - boxes[:, :2]
        areas = sizes.prod(axis=1)
        current = {track.id: center for track, center in zip(tracks, centers, strict=True)}
        shared = current.keys() & self.previous.keys()
        elapsed = seconds - self.previous_time if self.previous_time is not None else 1.0
        speeds = {key: float(np.linalg.norm(current[key] - self.previous[key])) / elapsed for key in shared}
        changes = [abs(speed - self.previous_speeds[key]) for key, speed in speeds.items()
                   if key in self.previous_speeds]

        max_iou = max_closing = 0.0
        minimum_gap = 1.0
        if len(boxes) > 1:
            first, second = np.triu_indices(len(boxes), k=1)
            intersection = np.maximum(0, np.minimum(boxes[first, 2:], boxes[second, 2:])
                                      - np.maximum(boxes[first, :2], boxes[second, :2])).prod(axis=1)
            max_iou = float((intersection / (areas[first] + areas[second] - intersection + 1e-8)).max())
            gaps = np.maximum(0, np.maximum(boxes[first, :2], boxes[second, :2])
                              - np.minimum(boxes[first, 2:], boxes[second, 2:]))
            minimum_gap = float(np.linalg.norm(gaps, axis=1).min())
            for i, a in enumerate(tracks):
                for b in tracks[i + 1:]:
                    if a.id in shared and b.id in shared:
                        old = np.linalg.norm(self.previous[a.id] - self.previous[b.id])
                        now = np.linalg.norm(current[a.id] - current[b.id])
                        max_closing = max(max_closing, float(old - now) / elapsed)

        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (96, 64))
        difference = cv2.absdiff(gray, self.previous_gray) / 255.0 if self.previous_gray is not None else np.zeros_like(gray)
        confidence = [track.confidence for track in tracks]
        count = len(tracks)
        features = np.array([
            count, sum(track.label == "person" for track in tracks),
            len(current.keys() - self.previous.keys()), len(self.previous.keys() - current.keys()),
            len(shared), np.mean(confidence) if confidence else 0.0,
            max(areas, default=0.0), np.mean(areas) if count else 0.0,
            max(speeds.values(), default=0.0), np.mean(list(speeds.values())) if speeds else 0.0,
            max(changes, default=0.0), np.mean(changes) if changes else 0.0,
            max_iou, minimum_gap, max_closing,
            difference.mean(), (difference > 0.10).mean(),
            np.quantile(difference, 0.95),
            np.abs(difference[:32]).mean(), np.abs(difference[32:]).mean(),
        ], dtype=np.float32)
        self.previous = current
        self.previous_speeds = speeds
        self.previous_gray = gray
        self.previous_time = seconds
        return features


def extract_windows(
    video: Path,
    tracker: YoloByteTracker,
    *,
    on_sample: Callable[[float, list[Track], int, int], None] | None = None,
    max_seconds: float | None = None,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    capture = cv2.VideoCapture(str(video))
    features = MotionFeatures()
    history = deque(maxlen=WINDOW_STEPS)
    times, windows = [], []
    frame_id = sample_id = 0
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not isfinite(fps) or fps < SAMPLE_FPS:
            raise ValueError(f"Expected readable footage at {SAMPLE_FPS} FPS or higher: {video}")
        if start_seconds > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(start_seconds * fps)))
            frame_id = int(capture.get(cv2.CAP_PROP_POS_FRAMES))
            sample_id = ceil(frame_id * SAMPLE_FPS / fps - 1e-9)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            seconds = frame_id / fps
            frame_id += 1
            if end_seconds is not None and seconds > end_seconds:
                break
            if max_seconds is not None and seconds > max_seconds:
                raise ValueError(f"Choose a recording under {max_seconds:g} seconds for video review.")
            if seconds + 1e-9 < sample_id / SAMPLE_FPS:
                continue
            sample_id += 1
            tracks = tracker.track(frame)
            if on_sample is not None:
                height, width = frame.shape[:2]
                on_sample(seconds, tracks, width, height)
            history.append(features.update(frame, tracks, seconds))
            if len(history) == WINDOW_STEPS:
                times.append(seconds)
                windows.append(np.stack(history))
    finally:
        capture.release()
    if not windows:
        raise ValueError(f"Clip is too short for a temporal window: {video}")
    return np.asarray(times), np.asarray(windows, dtype=np.float32)


class AccidentClassifier(nn.Sequential):
    def __init__(self) -> None:
        super().__init__(nn.Flatten(), nn.Linear(WINDOW_STEPS * FEATURE_COUNT, 48), nn.ReLU(),
                         nn.Dropout(0.2), nn.Linear(48, 1))


@dataclass(frozen=True)
class LearnedEvent:
    contact_time: float
    verification_time: float
    confidence: float


def verify_scores(times, probabilities, threshold: float, consecutive: int) -> list[LearnedEvent]:
    events = []
    streak = []
    cooldown_until = -1.0
    for seconds, probability in zip(times, probabilities, strict=True):
        if seconds < cooldown_until or probability < threshold:
            streak.clear()
            continue
        streak.append((float(seconds), float(probability)))
        if len(streak) == consecutive:
            events.append(LearnedEvent(streak[0][0], float(seconds), min(value for _, value in streak)))
            cooldown_until = seconds + 8.0
            streak.clear()
    return events


def predict_windows(model: AccidentClassifier, windows, mean, scale) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        tensor = torch.as_tensor(windows, dtype=torch.float32)
        return torch.sigmoid(model((tensor - mean) / scale)).flatten().cpu().numpy()
