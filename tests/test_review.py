from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.review import routes


def test_review_page_and_assets_are_available():
    with TestClient(app) as client:
        assert "Video analysis" in client.get("/review").text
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

    def analyze(path):
        uploaded.append(path)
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
