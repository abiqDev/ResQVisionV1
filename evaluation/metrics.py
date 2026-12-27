from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol


class TimedEvent(Protocol):
    @property
    def contact_time(self) -> float: ...

    @property
    def verification_time(self) -> float: ...


@dataclass(frozen=True)
class ClipScore:
    labelled_accident: bool
    candidate_near_label: bool
    matched_alert: bool
    unmatched_alerts: int
    verification_delay_seconds: float | None


def score_clip(
    accident_seconds: float | None,
    candidate_times: Iterable[float],
    events: Sequence[TimedEvent],
    match_window: float,
) -> ClipScore:
    if accident_seconds is None:
        return ClipScore(False, False, False, len(events), None)

    nearby = any(abs(time - accident_seconds) <= match_window for time in candidate_times)
    matching = [event for event in events if abs(event.contact_time - accident_seconds) <= match_window]
    if not matching:
        return ClipScore(True, nearby, False, len(events), None)

    closest = min(matching, key=lambda event: abs(event.contact_time - accident_seconds))
    delay = closest.verification_time - accident_seconds
    return ClipScore(True, nearby, True, len(events) - 1, delay)


def summarize(scores: list[ClipScore]) -> dict[str, int | float | None]:
    positives = sum(score.labelled_accident for score in scores)
    negatives = len(scores) - positives
    matched = sum(score.matched_alert for score in scores)
    unmatched = sum(score.unmatched_alerts for score in scores)
    false_positive_clips = sum(not score.labelled_accident and score.unmatched_alerts > 0 for score in scores)
    delays = [score.verification_delay_seconds for score in scores if score.verification_delay_seconds is not None]
    return {
        "accident_clips": positives,
        "normal_clips": negatives,
        "accident_clips_with_candidate_near_label": sum(score.candidate_near_label for score in scores),
        "matched_alerts": matched,
        "unmatched_alerts": unmatched,
        "precision": matched / (matched + unmatched) if matched + unmatched else None,
        "recall": matched / positives if positives else None,
        "false_positive_rate": false_positive_clips / negatives if negatives else None,
        "mean_verification_delay_seconds": sum(delays) / len(delays) if delays else None,
    }
