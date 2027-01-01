from collections import defaultdict
from math import floor, isfinite
from pathlib import Path

import cv2

from app.vision.camera_motion import CameraStability
from app.vision.learned import SAMPLE_FPS
from app.vision.detail_tracking import DetailTracker
from app.vision.frame_clock import FrameClock
from app.vision.vehicle_types import VEHICLE_TYPES, TrackTypeRefiner, VehicleTypeClassifier


TRACKING_FPS = 15
TRACKING_IMAGE_SIZE = 1280
RELIABLE_TRACK_HITS = 8
RELIABLE_TRACK_CONFIDENCE = 0.45


def reliable_track_ids(frames, *, minimum_hits=RELIABLE_TRACK_HITS, minimum_confidence=RELIABLE_TRACK_CONFIDENCE, protected_ids=()):
    """Keep identities supported by repeated measurements across a recorded clip."""
    scores = defaultdict(list)
    for frame in frames:
        for track in frame["tracks"]:
            scores[track["id"]].append(track["confidence"])
    reliable = set(protected_ids)
    for identity, values in scores.items():
        if len(values) >= minimum_hits and sum(values) / len(values) >= minimum_confidence:
            reliable.add(identity)
    return reliable


def reliable_review_frames(frames, *, minimum_hits=RELIABLE_TRACK_HITS, minimum_confidence=RELIABLE_TRACK_CONFIDENCE, protected_ids=()):
    reliable = reliable_track_ids(frames, minimum_hits=minimum_hits, minimum_confidence=minimum_confidence,
                                 protected_ids=protected_ids)
    return [{**frame, "tracks": [track for track in frame["tracks"] if track["id"] in reliable]} for frame in frames]


def collect_review_tracks(video: Path, weights: Path, vehicle_weights: Path | None = None, *, device: str = "cpu", tracker: DetailTracker | None = None, batch_size: int = 1, observe_stability: bool = True) -> dict:
    """Collect detailed road-user tracks for recorded-video playback."""
    capture = cv2.VideoCapture(str(video))
    frames = []
    track_ids = set()
    tracked_frames = 0
    frame_number = 0
    stability = CameraStability()
    pending = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not isfinite(fps) or fps < SAMPLE_FPS:
            raise ValueError(f"Expected readable footage at {SAMPLE_FPS} FPS or higher.")
        sample_rate = min(TRACKING_FPS, fps)
        clock = FrameClock(fps)
        next_sample = 0.0
        tracker = tracker or DetailTracker(weights, device=device, image_size=TRACKING_IMAGE_SIZE)
        refiner = TrackTypeRefiner(VehicleTypeClassifier(vehicle_weights, device=device)) if vehicle_weights and vehicle_weights.is_file() else None

        def flush():
            nonlocal tracked_frames, width, height
            if not pending:
                return
            batch = [item[0] for item in pending]
            observations = tracker.track_batch(batch) if batch_size > 1 else [tracker.track(batch[0])]
            for (frame, seconds, source_frame), tracks in zip(pending, observations, strict=True):
                if refiner:
                    refiner.observe(frame, tracks, seconds, len(frames))
                height, width = frame.shape[:2]
                track_ids.update(track.id for track in tracks)
                tracked_frames += bool(tracks)
                frames.append({
                    "time": round(seconds, 4), "source_frame": source_frame,
                    "tracks": [{
                        "id": track.id, "label": track.label, "confidence": round(track.confidence, 4),
                        "type_confidence": None, "detector_label": track.label,
                        "box": [round(max(0.0, min(1.0, value / scale)), 5)
                                for value, scale in zip(track.box, (width, height, width, height), strict=True)],
                    } for track in tracks],
                })
            pending.clear()

        width = height = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            seconds = clock.time(capture.get(cv2.CAP_PROP_POS_MSEC))
            source_frame = frame_number
            frame_number += 1
            if seconds > 300:
                raise ValueError("Choose a recording under 300 seconds for video review.")
            if observe_stability:
                stability.observe(frame, seconds)
            if fps > TRACKING_FPS and seconds + 1e-9 < next_sample:
                continue
            next_sample = (floor((seconds + 1e-9) * sample_rate) + 1) / sample_rate
            pending.append((frame, seconds, source_frame))
            if len(pending) >= batch_size:
                flush()
        flush()
    finally:
        capture.release()
    if not frames:
        raise ValueError("OpenCV could not decode any video frames.")
    if refiner:
        refiner.apply(frames)
    final_types = {track["id"]: track["label"] for frame in frames for track in frame["tracks"]}
    return {
        "frames": frames,
        "tracking_fps": round(sample_rate, 2),
        "tracking_image_size": TRACKING_IMAGE_SIZE,
        "time_basis": "presentation_timestamp",
        "frame_width": width,
        "frame_height": height,
        "camera_motion": stability.score(),
        "sampled_frames": len(frames),
        "tracked_frames": tracked_frames,
        "tracked_users": len(track_ids),
        "tracking_coverage": tracked_frames / len(frames),
        "vehicle_type_model": vehicle_weights.name if refiner else None,
        "vehicle_type_counts": {label: sum(value == label for value in final_types.values()) for label in (*VEHICLE_TYPES, "vehicle")},
    }
