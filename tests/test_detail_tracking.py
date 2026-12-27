from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("cv2")

from app.vision.detail_tracking import DetailTracker, partial_overlap_cost


def test_partial_occlusion_can_match_but_distant_vehicle_cannot():
    assert partial_overlap_cost((10, 10, 110, 100), (45, 35, 90, 65)) < 0.5
    assert partial_overlap_cost((10, 10, 110, 100), (200, 210, 250, 260)) == 1.0


def test_detail_tracker_draws_matched_detector_measurements():
    boxes = SimpleNamespace(xyxy=np.array([[20, 30, 60, 70]], dtype=float), conf=np.array([0.7]), cls=np.array([2]))
    boxes.cpu = lambda: boxes
    boxes.numpy = lambda: boxes
    tracker = DetailTracker.__new__(DetailTracker)
    tracker.model = SimpleNamespace(predict=lambda *args, **kwargs: [SimpleNamespace(boxes=boxes, names={2: "car"})])
    # Kalman position lags behind the current detection and must not determine the drawn box.
    tracker.tracker = SimpleNamespace(update=lambda *args: np.array([[0, 0, 40, 40, 9, 0.7, 2, 0]]))
    tracker.image_size, tracker.device, tracker.classes = 1280, "cpu", [2]
    result = tracker.track(np.zeros((100, 100, 3), dtype=np.uint8))
    assert result[0].id == 9
    assert result[0].box == (20.0, 30.0, 60.0, 70.0)
