from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("cv2")

from app.vision.image_evidence import event_image_score, image_tensor
from app.vision.learned import LearnedEvent
from training.evaluate_image_fusion import VideoEvidence, choose_threshold, evaluate
from training.prepare_images import Image, assign_groups, source_group


def test_image_preprocessing_preserves_the_full_scene_and_channel_order():
    frame = np.zeros((50, 100, 3), dtype=np.uint8)
    frame[:, :50] = (255, 0, 0)
    tensor = image_tensor(frame, 100)
    assert tuple(tensor.shape) == (3, 100, 100)
    assert tensor[:, 0, 0].tolist() == pytest.approx([114 / 255] * 3)
    assert tensor[:, 25, 0].tolist() == pytest.approx([0, 0, 1])
    assert tensor[:, 74, 99].tolist() == [0, 0, 0]


def test_image_dataset_groups_duplicates_and_excludes_conflicting_labels():
    assert source_group(Path("test10_22.jpg")) == "test10"
    assert source_group(Path("acc1 (4).jpg")) == "acc1"
    records = [Image(Path("a.jpg"), "accident", "test8", "same", 0),
               Image(Path("b.jpg"), "normal", "test9", "same", 0),
               Image(Path("c.jpg"), "normal", "test8", "other", 0b1111),
               Image(Path("d.jpg"), "normal", "test9", "other", 0b1111),
               Image(Path("e.jpg"), "accident", "test11", "unique", 0b11111)]
    groups, kept, conflicts, duplicates = assign_groups(records)
    assert conflicts == 2 and duplicates == 1 and len(kept) == 2
    assert groups["test8"] == groups["test9"] == groups["test11"]


def test_image_evidence_uses_only_frames_available_at_confirmation():
    points = [{"time": 1.0, "score": 0.1}, {"time": 1.6, "score": 0.4},
              {"time": 2.0, "score": 0.6}, {"time": 3.0, "score": 0.9}]
    assert event_image_score(points, 2.0, 2.5) == pytest.approx(0.5)
    assert event_image_score(points, 4.0, 4.5) is None


def test_calibration_retains_matched_events_and_reduces_false_alerts():
    event = LearnedEvent(2.0, 3.0, 0.8)
    positive = VideoEvidence(Path("positive.mp4"), "validation", 2.0, True, [event], [0.8])
    negative = VideoEvidence(Path("normal.mp4"), "validation", None, False, [event], [0.2])
    clips = [positive, negative]
    threshold = choose_threshold(clips)
    assert threshold is not None
    result = evaluate(clips, threshold)
    assert result["matched_alerts"] == 1 and result["unmatched_alerts"] == 0
    assert choose_threshold([positive, VideoEvidence(Path("n.mp4"), "validation", None, False, [event], [0.9])]) is None
