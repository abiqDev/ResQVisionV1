from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.review import routes
from app.review.models import DEFAULT_MODEL_PROFILE, FOCUSED_VEHICLE, LATEST_FUSION, LATEST_METRICS


def test_review_page_and_assets_are_available():
    with TestClient(app) as client:
        page = client.get("/review").text
        assert "Video analysis" in page
        assert '<option value="latest" selected>Latest Model</option>' in page
        assert client.get("/review/static/review.js").status_code == 200
        assert client.get("/review/static/review.css").status_code == 200


def test_samples_use_allowlisted_files_and_support_video_ranges(monkeypatch):
    sample = Path(__file__)
    monkeypatch.setattr(routes, "SAMPLES", {"demo": ("Demo", sample)})
    with TestClient(app) as client:
        assert client.get("/api/review/samples").json()[0]["id"] == "demo"
        assert client.get("/api/review/samples/other/video").status_code == 404
        response = client.get("/api/review/samples/demo/video", headers={"Range": "bytes=0-3"})
        assert response.status_code == 206
        assert response.content == sample.read_bytes()[:4]


def test_upload_is_deleted_after_analysis(monkeypatch):
    uploaded = []

    def analyze(path, model_profile):
        uploaded.append(path)
        assert model_profile == DEFAULT_MODEL_PROFILE
        assert path.read_bytes() == b"example video bytes"
        return {"events": []}

    monkeypatch.setattr(routes, "_analyze", analyze)
    with TestClient(app) as client:
        response = client.post("/api/review/analyze", content=b"example video bytes")
        assert response.status_code == 200
        assert response.json() == {"events": []}
    assert uploaded and not uploaded[0].exists()


def test_upload_size_limit(monkeypatch):
    monkeypatch.setattr(routes, "MAX_BYTES", 3)
    with TestClient(app) as client:
        assert client.post("/api/review/analyze", content=b"1234").status_code == 413
        assert client.post("/api/review/analyze", content=b"").status_code == 400


def test_latest_is_default_for_sample_and_previous_profiles_remain_selectable(monkeypatch):
    monkeypatch.setattr(routes, "SAMPLES", {"demo": ("Demo", Path(__file__))})
    monkeypatch.setattr(routes, "_analyze", lambda path, model_profile: {"model_profile": model_profile})
    with TestClient(app) as client:
        assert client.get("/api/review/models").json()["default_model"] == "latest"
        assert client.post("/api/review/samples/demo/analyze").json()["model_profile"] == "latest"
        for profile in ("current", "focused", "focused-standard", "focused-fusion"):
            response = client.post(f"/api/review/samples/demo/analyze?model_profile={profile}")
            assert response.json()["model_profile"] == profile
        assert client.post("/api/review/samples/demo/analyze?model_profile=unknown").status_code == 422


def test_latest_profile_uses_the_exact_fusion_evidence(monkeypatch, tmp_path):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    pytest.importorskip("cv2")
    from types import SimpleNamespace
    from app.review import analysis
    from app.vision import incident_fusion

    detector = tmp_path / "selected-detector.pt"
    image = tmp_path / "selected-image.pt"
    for path in (detector, image, tmp_path / FOCUSED_VEHICLE, tmp_path / LATEST_METRICS, tmp_path / LATEST_FUSION):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(analysis, "ROOT", tmp_path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    tracking = {"frames": [{"time": index / 15, "tracks": [
        {"id": 1, "confidence": 0.55}, {"id": 2, "confidence": 0.2}
    ]} for index in range(8)], "frame_width": 640, "frame_height": 480, "camera_motion": {}}
    calls = []

    def load_checkpoint(weights, root):
        assert weights == tmp_path / LATEST_FUSION and root == tmp_path
        return {}, {"detector": detector, "image": image}

    def track(video, weights, vehicle_weights, *, device, batch_size):
        calls.append("tracking")
        assert weights == detector and vehicle_weights == tmp_path / FOCUSED_VEHICLE
        assert device == "cuda:0" and batch_size == 4
        return tracking

    def fuse(video, observed, checkpoint, root, device):
        calls.append("verification")
        assert observed is tracking and checkpoint == tmp_path / LATEST_FUSION and root == tmp_path
        assert all("reliable" not in track for frame in observed["frames"] for track in frame["tracks"])
        assert device == "cuda:0"
        return SimpleNamespace(times=np.arange(5), candidate_scores=np.zeros(5), confirmation_scores=np.zeros(1),
                               candidate_threshold=0.35, confirmation_threshold=0.85, events=[])

    def classify(weights, device):
        calls.append("image")
        assert weights == image and device == "cuda:0"
        return SimpleNamespace(image_size=320)

    monkeypatch.setattr(incident_fusion, "load_fusion_checkpoint", load_checkpoint)
    monkeypatch.setattr(incident_fusion, "predict_fused", fuse)
    monkeypatch.setattr(analysis, "collect_review_tracks", track)
    monkeypatch.setattr(analysis, "camera_is_stable", lambda _: False)
    monkeypatch.setattr(analysis, "ImageEvidenceClassifier", classify)
    monkeypatch.setattr(analysis, "video_image_scores", lambda *args: [])
    result = analysis.analyze_recording(tmp_path / "video.mp4")
    assert calls == ["tracking", "verification", "image"]
    assert result["model_profile"] == "latest"
    assert result["verification_model"] == "Latest Model"
    assert result["device"] == "cuda:0"
    assert result["candidate_threshold"] == 0.35
    assert result["confirmation_threshold"] == 0.85
    assert result["tracking_reliability"]["reliable_users"] == 1
    assert [track["reliable"] for track in result["frames"][0]["tracks"]] == [True, False]
