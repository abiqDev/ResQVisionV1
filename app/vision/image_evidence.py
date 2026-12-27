"""Frame-level visual accident evidence from a YOLO classification model."""

from math import floor, isfinite
from pathlib import Path

import cv2
import numpy as np
import torch

from app.vision.frame_clock import FrameClock


IMAGE_SIZE = 224


def image_tensor(frame: np.ndarray, size: int = IMAGE_SIZE) -> torch.Tensor:
    """Fit the complete traffic scene into a square while preserving its aspect ratio."""
    height, width = frame.shape[:2]
    scale = min(size / width, size / height)
    resized = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                         interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    y, x = (size - resized.shape[0]) // 2, (size - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255)


class ImageEvidenceClassifier:
    def __init__(self, weights: Path, device: str = "cpu") -> None:
        from ultralytics import YOLO

        classifier = YOLO(str(weights), task="classify")
        if set(classifier.names.values()) != {"accident", "normal"}:
            raise ValueError("Expected a trained accident/normal image classifier.")
        self.image_size = int(classifier.ckpt.get("resqvision_image_size", IMAGE_SIZE))
        self.accident_index = next(index for index, name in classifier.names.items() if name == "accident")
        self.model = classifier.model.to(device).float().eval()
        self.device = device

    @torch.inference_mode()
    def predict(self, frames: list[np.ndarray]) -> list[float]:
        if not frames:
            return []
        batch = torch.stack([image_tensor(frame, self.image_size) for frame in frames]).to(self.device)
        probabilities, _ = self.model(batch)
        return probabilities[:, self.accident_index].cpu().tolist()


def video_image_scores(video: Path, classifier: ImageEvidenceClassifier, ranges=None) -> list[dict]:
    """Sample actual video frames at up to 5 FPS and classify them in batches."""
    capture = cv2.VideoCapture(str(video))
    frames, times, scores = [], [], []
    next_sample = 0.0

    def flush():
        scores.extend({"time": seconds, "score": probability}
                      for seconds, probability in zip(times, classifier.predict(frames), strict=True))
        frames.clear()
        times.clear()

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not isfinite(fps) or fps <= 0:
            raise ValueError("Expected readable video with a valid frame rate.")
        sample_rate = min(5, fps)
        clock = FrameClock(fps)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            seconds = clock.time(capture.get(cv2.CAP_PROP_POS_MSEC))
            if seconds + 1e-9 < next_sample:
                continue
            next_sample = (floor((seconds + 1e-9) * sample_rate) + 1) / sample_rate
            if ranges is not None and not any(start <= seconds <= end for start, end in ranges):
                continue
            frames.append(frame)
            times.append(seconds)
            if len(frames) == 16:
                flush()
        if frames:
            flush()
    finally:
        capture.release()
    return scores


def event_image_score(scores: list[dict], contact_time: float, verification_time: float) -> float | None:
    """Mean visual evidence from observable frames in the incident confirmation window."""
    observed = [point["score"] for point in scores if max(0, contact_time - 0.4) <= point["time"] <= verification_time]
    return sum(observed) / len(observed) if observed else None
