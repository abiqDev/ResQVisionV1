import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from app.vision.learned import AccidentClassifier, LearnedEvent, extract_windows, predict_windows, verify_scores
from app.vision.learned_verification import IncidentVerifier, confirmation_features, confirm_events, predict_confirmation
from app.vision.video import YoloByteTracker


@dataclass(frozen=True)
class Prediction:
    times: np.ndarray
    candidate_scores: np.ndarray
    confirmation_scores: np.ndarray
    candidate_threshold: float
    confirmation_threshold: float | None
    events: list[LearnedEvent]


def predict_video(
    video: Path, weights: Path, candidate_path: Path, verifier_path: Path | None,
    *, on_sample=None, max_seconds: float | None = None, device: str = "cpu",
) -> Prediction:
    torch.set_num_threads(min(4, torch.get_num_threads()))
    candidate = torch.load(candidate_path, weights_only=True, map_location="cpu")
    with weights.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != candidate["detector_sha256"]:
            raise ValueError("Use the same road-user detector weights used during training.")

    verification = None
    if verifier_path is not None:
        verification = torch.load(verifier_path, weights_only=True, map_location="cpu")
        with candidate_path.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != verification["candidate_sha256"]:
                raise ValueError("Use the candidate checkpoint associated with this incident verifier.")

    classifier = AccidentClassifier()
    classifier.load_state_dict(candidate["model"])
    tracker = YoloByteTracker(weights, device=device, image_size=candidate["image_size"])
    times, windows = extract_windows(video, tracker, on_sample=on_sample, max_seconds=max_seconds)
    probabilities = predict_windows(classifier, windows, candidate["mean"], candidate["scale"])
    if verification is None:
        threshold = candidate["threshold"]
        events = verify_scores(times, probabilities, threshold, candidate["consecutive"])
        return Prediction(times, probabilities, np.empty(0), threshold, None, events)

    verifier = IncidentVerifier()
    verifier.load_state_dict(verification["model"])
    confirmation = predict_confirmation(
        verifier, confirmation_features(windows), verification["mean"], verification["scale"]
    )
    candidate_threshold, confirmation_threshold = verification["thresholds"]
    events = confirm_events(
        times, probabilities, confirmation, candidate_threshold, confirmation_threshold,
        cooldown_seconds=verification.get("cooldown_seconds", 2.0),
        quiet_reset_steps=verification.get("quiet_reset_steps", 0),
    )
    return Prediction(times, probabilities, confirmation, candidate_threshold, confirmation_threshold, events)
