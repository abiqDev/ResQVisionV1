"""Local collision evidence for close, overlapping tracked road users."""

from dataclasses import dataclass
from itertools import combinations
from math import dist

import numpy as np

from app.vision.verification import _center, _diagonal, _iou


VEHICLES = {"car", "van", "truck", "bus", "motorcycle", "motorbike", "bicycle"}
MAX_CAMERA_MOTION = 0.35


@dataclass(frozen=True)
class ContactEvidence:
    track_ids: tuple[int, int]
    contact_time: float
    verification_time: float
    overlap: float
    relative_slowdown: float
    motion_change: float
    detector_confidence: float
    box: tuple[float, float, float, float]
    crossing_angle: float
    minimum_incoming_speed: float
    path_consistency: float
    stable_motion_change: float


@dataclass(frozen=True)
class ContactPolicy:
    minimum_overlap: float = 0.35
    minimum_relative_slowdown: float = 0.45
    minimum_motion_change: float = 0.25
    minimum_crossing_angle: float = 25.0
    minimum_incoming_speed: float = 0.5
    minimum_path_consistency: float = 0.75
    minimum_stable_motion_change: float = 0.2


def _velocity(first, second, elapsed):
    return (np.asarray(_center(second)) - np.asarray(_center(first))) / elapsed


def contact_evidence(frames: list[dict], width: int, height: int) -> list[ContactEvidence]:
    """Measure approach, contact and subsequent motion change using observed boxes only."""
    times = np.asarray([frame["time"] for frame in frames])
    observations = [{track["id"]: (tuple(value * scale for value, scale in zip(track["box"], (width, height, width, height), strict=True)), track["confidence"])
                     for track in frame["tracks"] if track.get("detector_label", track["label"]) in VEHICLES} for frame in frames]
    results = []
    for index, current in enumerate(observations):
        seconds = times[index]
        earlier = int(np.searchsorted(times, seconds - 0.4, side="right") - 1)
        before = int(np.searchsorted(times, seconds - 0.10, side="right") - 1)
        if earlier < 0 or before <= earlier or seconds - times[earlier] > 0.58:
            continue
        for first, second in combinations(current, 2):
            pair = (first, second)
            if not all(identity in observations[k] for k in (earlier, before) for identity in pair):
                continue
            boxes = [current[identity][0] for identity in pair]
            old = [observations[earlier][identity][0] for identity in pair]
            pre = [observations[before][identity][0] for identity in pair]
            initial_overlap = _iou(*boxes)
            if initial_overlap < 0.10 or _iou(*old) >= 0.10:
                continue
            scale = max(_diagonal(box) for box in boxes)
            approach = (dist(*map(_center, old)) - dist(*map(_center, boxes))) / scale
            if approach < 0.12:
                continue
            incoming = [_velocity(old_box, pre_box, times[before] - times[earlier]) for old_box, pre_box in zip(old, pre, strict=True)]
            speeds = [float(np.linalg.norm(velocity)) for velocity in incoming]
            relative_speed = float(np.linalg.norm(incoming[0] - incoming[1]))
            if relative_speed / scale < 0.7:
                continue
            if min(speeds) <= 0:
                continue
            crossing_angle = float(np.degrees(np.arccos(np.clip(np.dot(*incoming) / (speeds[0] * speeds[1]), -1, 1))))
            consistency = []
            for identity in pair:
                centers = [_center(observations[k][identity][0]) for k in range(earlier, before + 1) if identity in observations[k]]
                length = sum(dist(a, b) for a, b in zip(centers, centers[1:]))
                consistency.append(dist(centers[0], centers[-1]) / max(length, 1e-9) if len(centers) >= 3 else 0.0)
            peak_overlap = initial_overlap
            stop = int(np.searchsorted(times, seconds + 0.45, side="right"))
            for later in range(index + 1, stop):
                if not all(identity in observations[later] for identity in pair):
                    continue
                follow = [observations[later][identity][0] for identity in pair]
                peak_overlap = max(peak_overlap, _iou(*follow))
                elapsed = times[later] - seconds
                if elapsed < 0.18 or dist(*map(_center, follow)) > sum(map(_diagonal, follow)) / 2:
                    continue
                outgoing = [_velocity(box, follow_box, elapsed) for box, follow_box in zip(boxes, follow, strict=True)]
                slowdown = 1 - float(np.linalg.norm(outgoing[0] - outgoing[1])) / relative_speed
                change = max(float(np.linalg.norm(new - old_velocity)) / max(float(np.linalg.norm(old_velocity)), 0.5 * scale)
                             for old_velocity, new in zip(incoming, outgoing, strict=True))
                stable_changes = []
                for box, follow_box, old_velocity, new_velocity in zip(boxes, follow, incoming, outgoing, strict=True):
                    area_ratio = ((follow_box[2] - follow_box[0]) * (follow_box[3] - follow_box[1]) /
                                  max(1e-9, (box[2] - box[0]) * (box[3] - box[1])))
                    if 0.6 <= area_ratio <= 1.6:
                        stable_changes.append(float(np.linalg.norm(new_velocity - old_velocity)) / max(float(np.linalg.norm(old_velocity)), 0.5 * scale))
                # Preserve the actual contact location and the IDs that supplied evidence.
                region = (min(box[0] for box in boxes) / width, min(box[1] for box in boxes) / height,
                          max(box[2] for box in boxes) / width, max(box[3] for box in boxes) / height)
                confidence = min(current[identity][1] for identity in pair)
                results.append(ContactEvidence(tuple(sorted(pair)), float(seconds), float(times[later]), peak_overlap,
                                               slowdown, change, confidence, region, crossing_angle,
                                               min(speeds) / scale, min(consistency), max(stable_changes, default=0.0)))
    return results


def confirm_contacts(evidence: list[ContactEvidence], policy: ContactPolicy) -> list[ContactEvidence]:
    """Confirm observed contact followed by converging and abruptly changing motion."""
    confirmed = []
    for item in sorted(evidence, key=lambda item: item.verification_time):
        if (item.overlap < policy.minimum_overlap or item.relative_slowdown < policy.minimum_relative_slowdown
                or item.motion_change < policy.minimum_motion_change or item.crossing_angle < policy.minimum_crossing_angle
                or item.minimum_incoming_speed < policy.minimum_incoming_speed or item.path_consistency < policy.minimum_path_consistency
                or item.stable_motion_change < policy.minimum_stable_motion_change):
            continue
        if any(abs(item.contact_time - previous.contact_time) < 1.0 and set(item.track_ids) & set(previous.track_ids)
               for previous in confirmed):
            continue
        confirmed.append(item)
    return confirmed


def camera_is_stable(motion: float | None) -> bool:
    return motion is not None and motion <= MAX_CAMERA_MOTION
