import logging
import tempfile
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).with_name("static")
MAX_BYTES = 200 * 1024 * 1024
SAMPLES = {
    "accident": ("Real accident example", ROOT / "data/review-accident.mp4"),
    "normal": ("Normal traffic example", ROOT / "data/review-normal.mp4"),
    "car-van": ("Car / van test (ygTLvXB2H_o_01)", ROOT / "data/review-car-van.mp4"),
}
ANALYSIS_LOCK = Lock()
router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/review", include_in_schema=False)
def review_page():
    return FileResponse(STATIC / "index.html", media_type="text/html")


@router.get("/api/review/samples")
def review_samples():
    return [{"id": key, "name": name, "video_url": f"/api/review/samples/{key}/video"}
            for key, (name, path) in SAMPLES.items() if path.is_file()]


@router.get("/api/review/models")
def review_models():
    return {"fusion_ready": (ROOT / "models/incident-fusion-incident-focus-gpu-v1.pt").is_file()
            and (ROOT / "data/incident-focus-gpu-v1/fusion/metrics.json").is_file()}


def sample_path(sample_id: str) -> Path:
    sample = SAMPLES.get(sample_id)
    if sample is None or not sample[1].is_file():
        raise HTTPException(status_code=404, detail="This example is unavailable.")
    return sample[1]


@router.get("/api/review/samples/{sample_id}/video")
def sample_video(sample_id: str):
    return FileResponse(sample_path(sample_id), media_type="video/mp4")


def _analyze(path: Path, model_profile: str = "focused") -> dict:
    if not ANALYSIS_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Another video is being analyzed. Try again shortly.")
    try:
        from app.review.analysis import analyze_recording

        return analyze_recording(path, model_profile) if model_profile != "focused" else analyze_recording(path)
    except (ModuleNotFoundError, FileNotFoundError):
        raise HTTPException(status_code=503, detail="Install the vision dependencies and model checkpoints.") from None
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from None
    except Exception:
        logger.exception("Video review analysis failed")
        raise HTTPException(status_code=500, detail="Video analysis failed. Check the backend log.") from None
    finally:
        ANALYSIS_LOCK.release()


@router.post("/api/review/samples/{sample_id}/analyze")
async def analyze_sample(sample_id: str, model_profile: Literal["current", "focused", "focused-standard", "focused-fusion"] = "focused"):
    return await run_in_threadpool(_analyze, sample_path(sample_id), model_profile) if model_profile != "focused" else await run_in_threadpool(_analyze, sample_path(sample_id))


@router.post("/api/review/analyze")
async def analyze_upload(request: Request, model_profile: Literal["current", "focused", "focused-standard", "focused-fusion"] = "focused"):
    storage = ROOT / "storage/review"
    storage.mkdir(parents=True, exist_ok=True)
    path = None
    try:
        with tempfile.NamedTemporaryFile(dir=storage, suffix=".mp4", delete=False) as file:
            path = Path(file.name)
            size = 0
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(status_code=413, detail="Choose a video smaller than 200 MB.")
                file.write(chunk)
        if size == 0:
            raise HTTPException(status_code=400, detail="Choose a video first.")
        return await run_in_threadpool(_analyze, path, model_profile) if model_profile != "focused" else await run_in_threadpool(_analyze, path)
    finally:
        if path is not None:
            path.unlink(missing_ok=True)
