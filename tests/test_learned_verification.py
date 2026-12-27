import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("cv2")

from pathlib import Path

from app.vision.learned import FEATURE_COUNT, WINDOW_STEPS
from app.vision.learned_verification import (
    CONTEXT_FEATURE_COUNT, FOLLOW_UP_STEPS, PEAK_RADIUS, confirmation_features, confirm_events,
)
from training.__main__ import Clip
from training.verify import verification_examples
from training import refine_verification


def test_confirmation_waits_for_complete_follow_up_context():
    windows = np.stack([
        np.full((WINDOW_STEPS, FEATURE_COUNT), number, dtype=np.float32) for number in range(10)
    ])
    context = confirmation_features(windows)
    assert context.shape == (10 - FOLLOW_UP_STEPS, CONTEXT_FEATURE_COUNT)
    assert context[0, FEATURE_COUNT * 2:FEATURE_COUNT * 3].tolist() == [4] * FEATURE_COUNT
    assert context[0, FEATURE_COUNT * 4:].tolist() == [4] * FEATURE_COUNT
    assert len(confirmation_features(windows[:FOLLOW_UP_STEPS])) == 0


def test_single_confidence_spike_requires_additional_evidence():
    times = np.arange(15) / 5
    candidate = np.ones(len(times))
    confirmation = np.zeros(len(times) - FOLLOW_UP_STEPS)
    confirmation[3] = 0.95
    assert confirm_events(times, candidate, confirmation, 0.5, 0.7) == []


def test_peak_is_confirmed_later_and_nearby_duplicate_is_suppressed():
    times = np.arange(20) / 5
    candidate = np.ones(len(times))
    confirmation = np.zeros(len(times) - FOLLOW_UP_STEPS)
    confirmation[2:5] = [0.72, 0.9, 0.74]
    confirmation[8:11] = [0.73, 0.95, 0.75]
    events = confirm_events(times, candidate, confirmation, 0.5, 0.7)
    assert len(events) == 1
    assert events[0].contact_time == times[3]
    assert events[0].verification_time == times[3 + FOLLOW_UP_STEPS + PEAK_RADIUS]


def test_episode_waits_for_sustained_quiet_before_rearming():
    times = np.arange(55) / 5
    candidate = np.ones(len(times))
    confirmation = np.zeros(len(times) - FOLLOW_UP_STEPS)
    confirmation[2:5] = [0.72, 0.9, 0.74]
    confirmation[8:11] = [0.73, 0.95, 0.75]  # Only three quiet observations.
    confirmation[34:37] = [0.72, 0.91, 0.74]
    events = confirm_events(times, candidate, confirmation, 0.5, 0.7, cooldown_seconds=0.0, quiet_reset_steps=5)
    assert [event.contact_time for event in events] == [times[3], times[35]]


def test_training_uses_off_time_alerts_as_hard_negatives():
    times = np.arange(45) / 5
    windows = np.zeros((len(times), WINDOW_STEPS, FEATURE_COUNT), dtype=np.float32)
    clips = [Clip(Path("train.mp4"), "train", 3.0, times, windows),
             Clip(Path("validation.mp4"), "validation", None, times, windows + 99)]
    candidate = np.ones(len(times))
    x, labels, weights = verification_examples(clips, [candidate, candidate])
    assert x.max() == 0
    assert labels.sum() > 0
    assert (weights[labels == 0] == 2).all()
    assert (weights[labels == 1] == 1).all()


def test_calibration_rejects_lower_recall_even_with_fewer_false_alerts(monkeypatch):
    def evaluate(*args, thresholds=None, **kwargs):
        if len(args) == 5:
            thresholds = args[4]
        if thresholds is None:
            return {"matched_alerts": 6, "unmatched_alerts": 18, "precision": 0.25,
                    "recall": 0.35, "false_positive_rate": 0.17}, []
        if thresholds == (0.6, 0.35):
            return {"matched_alerts": 8, "unmatched_alerts": 10, "precision": 8 / 18,
                    "recall": 0.47, "false_positive_rate": 0.12}, []
        return {"matched_alerts": 4, "unmatched_alerts": 2, "precision": 4 / 6,
                "recall": 0.23, "false_positive_rate": 0.0}, []

    monkeypatch.setattr(refine_verification, "evaluate_method", evaluate)
    policy = refine_verification.select_episode_policy([], [], [], {})
    assert policy["thresholds"] == (0.6, 0.35)
