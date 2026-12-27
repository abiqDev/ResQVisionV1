"""High-resolution road-user measurements with occlusion-aware ByteTrack association."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.vision.verification import Track
from app.vision.video import ROAD_USERS


def partial_overlap_cost(first, second) -> float:
    """Allow nearby partial detections during occlusion without matching distant boxes."""
    a, b = np.asarray(first), np.asarray(second)
    a_size, b_size = a[2:] - a[:2], b[2:] - b[:2]
    smaller = min(float(a_size.prod()), float(b_size.prod()))
    if smaller <= 0:
        return 1.0
    intersection = float(np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod())
    containment = intersection / smaller
    distance = float(np.linalg.norm((a[:2] + a[2:] - b[:2] - b[2:]) / 2))
    diagonal = max(float(np.linalg.norm(a_size)), float(np.linalg.norm(b_size)))
    if containment < 0.35 or distance > 0.6 * diagonal:
        return 1.0
    return 0.5 * (1 - containment) + 0.5 * distance / diagonal


def _tracker():
    from ultralytics.trackers.basetrack import TrackState
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.utils import matching

    class OcclusionByteTracker(BYTETracker):
        def _second_association(self, strack_pool, u_track, detections_second, activated, refind, lost):
            # The normal second pass only considers currently active tracks. A recently
            # lost, established identity can also match a visible fragment of a vehicle.
            remaining = [strack_pool[index] for index in u_track if strack_pool[index].state == TrackState.Tracked
                         or (strack_pool[index].state == TrackState.Lost and self.frame_id - strack_pool[index].end_frame <= 3)]
            if remaining and detections_second:
                costs = matching.iou_distance(remaining, detections_second)
                for i, track in enumerate(remaining):
                    for j, detection in enumerate(detections_second):
                        if track.cls == detection.cls and track.is_activated:
                            cost = partial_overlap_cost(track.xyxy, detection.xyxy)
                            if track.state == TrackState.Lost:
                                cost += 0.08
                            costs[i, j] = min(costs[i, j], cost)
                matches, unmatched, _ = matching.linear_assignment(costs, thresh=0.5)
                self._apply_matches(matches, remaining, detections_second, activated, refind)
            else:
                unmatched = range(len(remaining))
            for index in unmatched:
                track = remaining[index]
                if track.state == TrackState.Tracked:
                    track.mark_lost()
                    lost.append(track)

    return OcclusionByteTracker(SimpleNamespace(track_high_thresh=0.20, track_low_thresh=0.06, new_track_thresh=0.20,
                                                 track_buffer=22, match_thresh=0.85, fuse_score=False))


class DetailTracker:
    def __init__(self, weights: Path, *, device: str = "cpu", image_size: int = 1280) -> None:
        from ultralytics import YOLO

        self.model = YOLO(str(weights), task="detect")
        self.device = device
        self.image_size = image_size
        self.classes = [index for index, name in self.model.names.items() if name in ROAD_USERS]
        self.tracker = _tracker()

    def reset(self) -> None:
        self.tracker = _tracker()

    def track(self, frame) -> list[Track]:
        result = self.model.predict(frame, imgsz=self.image_size, device=self.device, classes=self.classes,
                                    conf=0.07, iou=0.78, agnostic_nms=True, verbose=False)[0]
        return self._associate(frame, result)

    def track_batch(self, frames) -> list[list[Track]]:
        """Batch detector inference while preserving sequential ByteTrack updates."""
        if not frames:
            return []
        results = self.model.predict(frames, imgsz=self.image_size, device=self.device, classes=self.classes,
                                     conf=0.07, iou=0.78, agnostic_nms=True, verbose=False)
        return [self._associate(frame, result) for frame, result in zip(frames, results, strict=True)]

    def _associate(self, frame, result) -> list[Track]:
        detections = result.boxes.cpu().numpy()
        associated = self.tracker.update(detections, frame)
        tracks = []
        for row in associated:
            detection_index = int(row[-1])
            # Kalman filtering associates identities. Use the matched detection for
            # the actual box size and position, including clipped small vehicles.
            box = tuple(map(float, detections.xyxy[detection_index]))
            if np.isfinite(box).all() and box[2] > box[0] and box[3] > box[1]:
                tracks.append(Track(int(row[4]), result.names[int(detections.cls[detection_index])], box,
                                    float(detections.conf[detection_index])))
        return tracks
