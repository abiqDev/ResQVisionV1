from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations
from math import dist, hypot, isfinite

Box = tuple[float, float, float, float]
TrackPair = tuple[int, int]


@dataclass(frozen=True)
class Track:
    id: int
    label: str
    box: Box
    confidence: float


@dataclass(frozen=True)
class VerificationRules:
    motion_window: float = 0.4
    contact_iou: float = 0.12
    minimum_approach: float = 0.15
    minimum_incoming_speed: float = 0.5
    settling_time: float = 0.2
    stationary_window: float = 0.6
    maximum_drift: float = 0.12
    maximum_track_gap: float = 0.35
    candidate_timeout: float = 2.0
    repeat_cooldown: float = 8.0


@dataclass(frozen=True)
class VerifiedEvent:
    track_ids: TrackPair
    contact_time: float
    verification_time: float
    contact_iou: float
    confidence: float


@dataclass(frozen=True)
class _Sample:
    time: float
    track: Track


@dataclass(frozen=True)
class _Candidate:
    time: float
    overlap: float
    incoming_tracks: tuple[int, ...]
    confidence: float


def _iou(first: Box, second: Box) -> float:
    width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = width * height
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (first_area + second_area - intersection)


def _center(box: Box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _diagonal(box: Box) -> float:
    return hypot(box[2] - box[0], box[3] - box[1])


class AccidentVerifier:
    """Verify a possible collision from tracks on one video timeline."""

    def __init__(
        self,
        rules: VerificationRules = VerificationRules(),
        *,
        on_candidate: Callable[[float], None] | None = None,
    ) -> None:
        self.rules = rules
        self.candidate_count = 0
        self._on_candidate = on_candidate
        self._latest_time = -1.0
        self._history: dict[int, deque[_Sample]] = {}
        self._candidates: dict[TrackPair, _Candidate] = {}
        self._cooldown_until: dict[int, float] = {}

    def update(self, seconds: float, tracks: list[Track]) -> list[VerifiedEvent]:
        if not isfinite(seconds) or seconds < 0 or seconds <= self._latest_time:
            raise ValueError("Video timestamps must increase from a nonnegative starting time.")
        self._latest_time = seconds
        current = {track.id: track for track in tracks}
        self._record_observations(seconds, tracks)
        self._cooldown_until = {
            track_id: until for track_id, until in self._cooldown_until.items() if until > seconds
        }

        verified = []
        for pair, candidate in list(self._candidates.items()):
            if (
                seconds - candidate.time > self.rules.candidate_timeout
                or any(track_id not in self._history for track_id in pair)
                or any(track_id in self._cooldown_until for track_id in pair)
            ):
                del self._candidates[pair]
                continue
            if not all(track_id in current for track_id in pair):
                continue

            first, second = (current[track_id] for track_id in pair)
            distance = dist(_center(first.box), _center(second.box))
            if distance > (_diagonal(first.box) + _diagonal(second.box)) / 2:
                del self._candidates[pair]
            elif any(self._has_stopped(track_id, seconds, candidate) for track_id in candidate.incoming_tracks):
                verified.append(VerifiedEvent(
                    pair, candidate.time, seconds, candidate.overlap,
                    min(candidate.confidence, first.confidence, second.confidence),
                ))
                del self._candidates[pair]
                for track_id in pair:
                    self._cooldown_until[track_id] = seconds + self.rules.repeat_cooldown

        available = sorted(current.keys() - self._cooldown_until.keys())
        for first_id, second_id in combinations(available, 2):
            pair = (first_id, second_id)
            if pair in self._candidates:
                continue
            candidate = self._find_contact(seconds, current[first_id], current[second_id])
            if candidate is not None:
                self._candidates[pair] = candidate
                self.candidate_count += 1
                if self._on_candidate is not None:
                    self._on_candidate(candidate.time)
        return verified

    def _record_observations(self, seconds: float, tracks: list[Track]) -> None:
        for track_id, history in list(self._history.items()):
            if seconds - history[-1].time > self.rules.maximum_track_gap:
                del self._history[track_id]
                for pair in list(self._candidates):
                    if track_id in pair:
                        del self._candidates[pair]

        window = max(self.rules.motion_window, self.rules.stationary_window)
        for track in tracks:
            history = self._history.setdefault(track.id, deque())
            history.append(_Sample(seconds, track))
            while len(history) > 1 and history[1].time <= seconds - window:
                history.popleft()

    def _find_contact(self, seconds: float, first: Track, second: Track) -> _Candidate | None:
        overlap = _iou(first.box, second.box)
        if overlap < self.rules.contact_iou or first.label == second.label == "person":
            return None

        previous_time = seconds - self.rules.motion_window
        old_first = self._sample_at(first.id, previous_time)
        old_second = self._sample_at(second.id, previous_time)
        if old_first is None or old_second is None:
            return None
        if _iou(old_first.track.box, old_second.track.box) >= self.rules.contact_iou:
            return None

        previous_distance = dist(_center(old_first.track.box), _center(old_second.track.box))
        current_distance = dist(_center(first.box), _center(second.box))
        scale = max(_diagonal(first.box), _diagonal(second.box))
        if (previous_distance - current_distance) / scale < self.rules.minimum_approach:
            return None

        incoming = []
        for track, old in ((first, old_first), (second, old_second)):
            displacement = dist(_center(track.box), _center(old.track.box))
            speed = displacement / _diagonal(old.track.box) / (seconds - old.time)
            if speed >= self.rules.minimum_incoming_speed:
                incoming.append(track.id)
        if incoming:
            return _Candidate(seconds, overlap, tuple(incoming), min(first.confidence, second.confidence))
        return None

    def _sample_at(self, track_id: int, time: float) -> _Sample | None:
        return next((sample for sample in reversed(self._history[track_id]) if sample.time <= time), None)

    def _has_stopped(self, track_id: int, seconds: float, candidate: _Candidate) -> bool:
        anchor = self._sample_at(track_id, seconds - self.rules.stationary_window)
        if anchor is None or anchor.time < candidate.time + self.rules.settling_time:
            return False
        center = _center(anchor.track.box)
        drift_limit = _diagonal(anchor.track.box) * self.rules.maximum_drift
        return all(
            dist(center, _center(sample.track.box)) <= drift_limit
            for sample in self._history[track_id]
            if sample.time >= anchor.time
        )
