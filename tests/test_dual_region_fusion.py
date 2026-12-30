from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
cv2 = pytest.importorskip("cv2")
pytest.importorskip("ultralytics")

from app.vision.incident_fusion import FusionHead, build_fusion_features, fusion_probabilities, visual_scores
from app.vision.learned import FEATURE_COUNT, WINDOW_STEPS
from app.vision.learned_verification import FOLLOW_UP_STEPS
from training.train_dual_region_fusion import expanded_columns, extend_head


def test_auxiliary_features_preserve_original_fusion_inputs_and_predictions():
    rng = np.random.default_rng(307895)
    windows = rng.normal(size=(20, WINDOW_STEPS, FEATURE_COUNT)).astype(np.float32)
    motion = rng.random(20).astype(np.float32)
    confirmation = rng.random(20 - FOLLOW_UP_STEPS).astype(np.float32)
    visual = rng.random((20, 2)).astype(np.float32)
    expanded_visual = np.column_stack((visual, rng.random(20).astype(np.float32)))
    old = build_fusion_features(windows, motion, confirmation, visual)
    new = build_fusion_features(windows, motion, confirmation, expanded_visual)
    for before, after, groups in zip(old, new, (3, 5), strict=True):
        old_columns, added_columns = expanded_columns(before.shape[1], groups)
        np.testing.assert_array_equal(before, after[:, old_columns])
        original = FusionHead(before.shape[1]).eval()
        weights = {"model": original.state_dict(), "mean": torch.zeros(before.shape[1]), "scale": torch.ones(before.shape[1])}
        expanded = extend_head(weights, after[:, added_columns], groups)
        model = FusionHead(after.shape[1]).eval()
        model.load_state_dict(expanded["model"])
        np.testing.assert_allclose(fusion_probabilities(original, before, weights["mean"], weights["scale"]),
                                   fusion_probabilities(model, after, expanded["mean"], expanded["scale"]), atol=1e-6, rtol=1e-6)


def test_visual_scoring_keeps_primary_and_auxiliary_region_columns(monkeypatch):
    image = np.zeros((32, 32, 3), dtype=np.uint8)

    class Capture:
        def __init__(self, _path):
            self.index = 0

        def isOpened(self):
            return True

        def get(self, property_id):
            return 5.0 if property_id == cv2.CAP_PROP_FPS else max(0, self.index - 1) * 200.0

        def read(self):
            self.index += 1
            return (True, image) if self.index <= 3 else (False, None)

        def release(self):
            pass

    # Ultralytics boxes support len() and expose confidence tensors.
    class Boxes:
        def __init__(self, score):
            self.conf = torch.tensor([score])

        def __len__(self):
            return 1

    primary = SimpleNamespace(overrides={"imgsz": 832}, predict=lambda frames, **kwargs: [SimpleNamespace(boxes=Boxes(0.3)) for _ in frames])
    auxiliary = SimpleNamespace(overrides={"imgsz": 832}, predict=lambda frames, **kwargs: [SimpleNamespace(boxes=Boxes(0.8)) for _ in frames])
    classifier = SimpleNamespace(predict=lambda frames: [0.2] * len(frames))
    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    times = np.array([0.0, 0.2, 0.4])
    primary_scores = visual_scores("clip.mp4", times, classifier, primary, "cpu")
    result = visual_scores("clip.mp4", times, classifier, primary, "cpu", auxiliary_region_detector=auxiliary)
    np.testing.assert_allclose(primary_scores, result[:, :2])
    np.testing.assert_allclose(result[:, 2], 0.8)
