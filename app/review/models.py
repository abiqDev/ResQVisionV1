"""Model profiles exposed by the video review dashboard."""

from pathlib import Path
from typing import Literal


ModelProfile = Literal["latest", "current", "focused", "focused-standard", "focused-fusion"]
DEFAULT_MODEL_PROFILE: ModelProfile = "latest"
FOCUSED_VEHICLE = Path("models/vehicle-types-car-truck-v1.pt")
LATEST_FUSION = Path("models/incident-fusion-mixed-annotations-v4.pt")
LATEST_METRICS = Path("data/incident-mixed-annotations-v4/metrics.json")
EXPERIMENTAL_FUSION = Path("models/incident-fusion-incident-focus-gpu-v1.pt")
EXPERIMENTAL_METRICS = Path("data/incident-focus-gpu-v1/fusion/metrics.json")


def latest_model_available(root: Path) -> bool:
    required = (
        LATEST_FUSION,
        LATEST_METRICS,
        FOCUSED_VEHICLE,
        Path("models/accident-image-dataset3-focus-v1.pt"),
        Path("data/incident-real-refinement-v1/region-detector/weights/best.pt"),
        Path("data/focused-real-gpu-v1/detector/weights/best.pt"),
        Path("models/accident-detail-event-full-focused-real-gpu-v1.pt"),
        Path("models/accident-detail-verifier-full-focused-real-gpu-v1.pt"),
    )
    return all((root / path).is_file() for path in required)
