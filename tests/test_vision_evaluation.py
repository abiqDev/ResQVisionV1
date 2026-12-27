from app.vision.verification import AccidentVerifier, Track, VerifiedEvent
from evaluation.metrics import score_clip, summarize


def event(contact, confirmed):
    return VerifiedEvent((1, 2), contact, confirmed, 0.2, 0.9)


def test_late_alert_remains_unmatched():
    score = score_clip(4.0, [15.1], [event(15.1, 16.0)], 1.0)

    assert not score.candidate_near_label
    assert not score.matched_alert
    assert score.unmatched_alerts == 1
    assert score.verification_delay_seconds is None


def test_matching_prefers_closest_contact_and_counts_extra_alerts():
    score = score_clip(4.0, [4.75, 4.25], [event(4.75, 5.5), event(4.25, 5.0)], 1.0)

    assert score.candidate_near_label
    assert score.matched_alert
    assert score.unmatched_alerts == 1
    assert score.verification_delay_seconds == 1.0


def test_summary_uses_accident_clips_for_recall_and_normal_clips_for_false_positive_rate():
    scores = [
        score_clip(4.0, [4.25], [event(4.25, 5.0)], 1.0),
        score_clip(4.0, [4.75], [], 1.0),
        score_clip(None, [], [], 1.0),
        score_clip(None, [4.0], [event(4.0, 5.0)], 1.0),
    ]

    result = summarize(scores)

    assert result["accident_clips_with_candidate_near_label"] == 2
    assert result["precision"] == result["recall"] == result["false_positive_rate"] == 0.5
    assert result["mean_verification_delay_seconds"] == 1.0


def test_precision_is_undefined_when_verifier_emits_no_alerts():
    result = summarize([score_clip(4.0, [], [], 1.0)])

    assert result["precision"] is None
    assert result["recall"] == 0.0
    assert result["false_positive_rate"] is None


def test_verifier_reports_candidate_time_before_confirmation():
    candidates = []
    verifier = AccidentVerifier(on_candidate=candidates.append)
    for frame in range(6):
        x = 20 + frame * 10
        tracks = [Track(1, "car", (x, 0, x + 30, 30), 0.85), Track(2, "car", (90, 0, 120, 30), 0.9)]
        assert verifier.update(frame / 10, tracks) == []

    assert candidates == [0.5]
