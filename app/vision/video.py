from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from app.vision.verification import AccidentVerifier, Track, VerifiedEvent

ROAD_USERS = {"person", "bicycle", "car", "van", "motorcycle", "motorbike", "bus", "truck"}


class YoloByteTracker:
    def __init__(self, weights: Path, *, device: str, image_size: int) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(weights), task="detect")
        self.device = device
        self.image_size = image_size
        self.classes = [class_id for class_id, name in self.model.names.items() if name in ROAD_USERS]
        if not self.classes:
            raise ValueError("The YOLO weights must contain supported road-user classes.")

    def reset(self) -> None:
        """Start an independent recording while retaining the loaded detector."""
        for tracker in getattr(self.model.predictor, "trackers", ()):
            tracker.reset()

    def track(self, frame) -> list[Track]:
        result = self.model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=self.classes,
            device=self.device,
            imgsz=self.image_size,
            conf=0.15,
            verbose=False,
        )[0]
        if result.boxes is None or result.boxes.id is None:
            return []
        boxes = result.boxes.cpu().numpy()
        tracks = []
        for track_id, class_id, coords, score in zip(boxes.id, boxes.cls, boxes.xyxy, boxes.conf, strict=True):
            x1, y1, x2, y2 = map(float, coords)
            if all(map(isfinite, (x1, y1, x2, y2, score))) and x2 > x1 and y2 > y1:
                tracks.append(Track(int(track_id), result.names[int(class_id)], (x1, y1, x2, y2), float(score)))
        return tracks


@dataclass(frozen=True)
class VideoSummary:
    frames: int
    tracked_frames: int
    candidates: int
    verified_events: int


def analyze_video(
    video: Path,
    tracker: YoloByteTracker,
    on_verified: Callable[[VerifiedEvent], None],
    *,
    on_candidate: Callable[[float], None] | None = None,
) -> VideoSummary:
    import cv2

    capture = cv2.VideoCapture(str(video))
    verifier = AccidentVerifier(on_candidate=on_candidate)
    frames = tracked_frames = verified = 0
    try:
        if not capture.isOpened():
            raise ValueError(f"OpenCV could not open the video: {video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not isfinite(fps) or fps <= 0:
            raise ValueError("The video must have a valid frame rate.")

        while True:
            ok, frame = capture.read()
            if not ok:
                break
            tracks = tracker.track(frame)
            tracked_frames += bool(tracks)
            for event in verifier.update(frames / fps, tracks):
                on_verified(event)
                verified += 1
            frames += 1
    finally:
        capture.release()

    if frames == 0:
        raise ValueError("OpenCV could not decode any video frames.")
    return VideoSummary(frames, tracked_frames, verifier.candidate_count, verified)
