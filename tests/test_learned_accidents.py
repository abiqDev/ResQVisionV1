from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("cv2")

from app.vision.learned import FEATURE_COUNT, WINDOW_STEPS, MotionFeatures, verify_scores
from app.vision.detail_prediction import detailed_windows, pad_motion_history
from app.vision.verification import Track
from training.__main__ import Clip, training_examples
from training.prepare import group_for


def test_motion_features_capture_track_loss():
    image = np.zeros((64, 96, 3), dtype=np.uint8)
    features = MotionFeatures()
    first = features.update(image, [Track(1, "car", (0, 0, 10, 10), 0.9)], 0.0)
    second = features.update(image, [], 0.2)
    assert first.shape == second.shape == (FEATURE_COUNT,)
    assert first[0] == 1 and second[0] == 0
    assert second[3] == 1
    assert np.isfinite(second).all()


def test_partial_history_preserves_complete_motion_windows(monkeypatch):
    import cv2

    class Capture:
        def __init__(self, _path):
            self.index = 0

        def isOpened(self):
            return True

        def get(self, property_id):
            return 5.0 if property_id == cv2.CAP_PROP_FPS else max(0, self.index - 1) * 200.0

        def read(self):
            if self.index == 15:
                return False, None
            frame = np.full((64, 96, 3), self.index, dtype=np.uint8)
            self.index += 1
            return True, frame

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    tracking = {"frames": [{"time": index / 5, "tracks": []} for index in range(15)]}
    full_times, full_windows = detailed_windows(Path("clip.mp4"), tracking)
    times, windows = detailed_windows(Path("clip.mp4"), tracking, include_partial_history=True)
    np.testing.assert_allclose(times[WINDOW_STEPS-1:], full_times)
    np.testing.assert_array_equal(windows[WINDOW_STEPS-1:], full_windows)
    assert times[0] == 0.0
    for index in range(WINDOW_STEPS - 1):
        np.testing.assert_array_equal(windows[index], pad_motion_history(full_windows[0, :index+1]))


def test_verifier_requires_consecutive_confidence_and_suppresses_repeats():
    events = verify_scores([0, 0.2, 0.4, 0.6, 0.8, 1.0], [0.8, 0.1, 0.9, 0.9, 0.9, 0.9], 0.7, 2)
    assert len(events) == 1
    assert events[0].contact_time == 0.4
    assert events[0].verification_time == 0.6


def test_training_windows_use_only_train_partition():
    times = np.array([1.0, 2.0, 3.0, 5.0, 5.5, 8.0])
    windows = np.zeros((len(times), WINDOW_STEPS, FEATURE_COUNT), dtype=np.float32)
    clips = [
        Clip(Path("train.mp4"), "train", 5.0, times, windows),
        Clip(Path("test.mp4"), "test", None, times, windows + 99),
    ]
    x, y = training_examples(clips)
    assert len(x) == 5
    assert y.tolist() == [0, 0, 0, 1, 1]
    assert x.max() == 0


def test_source_group_keeps_video_segments_together():
    assert group_for(Path("video33_01.mp4")) == group_for(Path("video33_02.mp4"))
    assert group_for(Path("hSt-aJwZqsY_2_00.mp4")) == group_for(Path("hSt-aJwZqsY_8_00.mp4"))
