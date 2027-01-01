from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
pytest.importorskip("torch")

from app.review import tracking
from app.vision.verification import Track


def test_review_reliability_retains_small_persistent_and_protected_tracks():
    small = {"id": 1, "confidence": 0.4, "box": [0, 0, 0.01, 0.01]}
    noise = {"id": 2, "confidence": 0.2, "box": [0, 0, 0.1, 0.1]}
    incident = {"id": 3, "confidence": 0.1, "box": [0, 0, 0.02, 0.02]}
    frames = [{"time": 0, "tracks": [small, noise, incident]},
              {"time": 0.1, "tracks": [small]}, {"time": 0.2, "tracks": [small]}]

    refined = tracking.reliable_review_frames(frames, minimum_hits=3, minimum_confidence=0.25, protected_ids=[3])

    assert [track["id"] for track in refined[0]["tracks"]] == [1, 3]
    assert [track["id"] for track in refined[1]["tracks"]] == [1]
    assert len(frames[0]["tracks"]) == 3


@pytest.mark.parametrize("fps,expected", [(20, 15), (8, 8)])
def test_review_tracking_samples_up_to_fifteen_frames_per_second(monkeypatch, fps, expected):
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    images = iter([image] * fps)
    capture = SimpleNamespace(
        get=lambda _: fps, isOpened=lambda: True,
        read=lambda: (True, frame) if (frame := next(images, None)) is not None else (False, None),
        release=lambda: None,
    )
    monkeypatch.setattr(tracking.cv2, "VideoCapture", lambda _: capture)

    settings = []
    observations = iter([[Track(7, "car", (20, 10, 100, 50), 0.9)]] * (expected - 1) + [[]])

    def create_tracker(weights, **kwargs):
        settings.append(kwargs)
        return SimpleNamespace(track=lambda frame: next(observations))

    monkeypatch.setattr(tracking, "DetailTracker", create_tracker)
    result = tracking.collect_review_tracks(Path("sample.mp4"), Path("weights.pt"))

    assert settings == [{"device": "cpu", "image_size": 1280}]
    assert result["tracking_fps"] == expected
    assert result["sampled_frames"] == expected
    assert result["tracked_frames"] == expected - 1
    assert result["tracked_users"] == 1
    assert result["frames"][0]["tracks"][0]["box"] == [0.1, 0.1, 0.5, 0.5]
    assert result["frames"][-1]["tracks"] == []
    assert result["tracking_coverage"] == pytest.approx((expected - 1) / expected)
