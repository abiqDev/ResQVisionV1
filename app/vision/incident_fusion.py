"""Combine motion, visual classification and annotated accident-region evidence."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from app.vision.frame_clock import FrameClock
from app.vision.image_evidence import ImageEvidenceClassifier
from app.vision.learned_verification import FOLLOW_UP_STEPS, confirmation_features, confirm_events
from app.vision.prediction import Prediction


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


class FusionHead(nn.Sequential):
    def __init__(self, features: int):
        super().__init__(nn.Linear(features, 64), nn.ReLU(), nn.Dropout(0.25), nn.Linear(64, 1))


def visual_scores(video: Path, times: np.ndarray, classifier: ImageEvidenceClassifier, region_detector, device: str,
                  batch_size: int = 8, auxiliary_region_detector=None) -> np.ndarray:
    """Score the exact presentation times of the cached motion windows."""
    capture = cv2.VideoCapture(str(video))
    pending, scores = [], []
    index = 0

    def flush():
        if not pending:
            return
        image_probability = classifier.predict(pending)
        detectors = [region_detector]
        if auxiliary_region_detector is not None:
            detectors.append(auxiliary_region_detector)
        confidence_columns = []
        for detector in detectors:
            # Use each checkpoint's trained input resolution.
            image_size = detector.overrides.get("imgsz", 640)
            results = detector.predict(pending, imgsz=image_size, device=device, conf=0.01, max_det=20, verbose=False)
            confidence_columns.append([float(result.boxes.conf.max()) if len(result.boxes) else 0.0 for result in results])
        scores.extend(zip(image_probability, *confidence_columns, strict=True))
        pending.clear()

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError("Unreadable video for visual incident evidence.")
        clock = FrameClock(fps)
        while index < len(times):
            ok, frame = capture.read()
            if not ok:
                break
            seconds = clock.time(capture.get(cv2.CAP_PROP_POS_MSEC))
            if seconds + 1e-5 < times[index]:
                continue
            if abs(seconds - times[index]) > 0.2:
                raise ValueError("Visual evidence could not be aligned to the motion timeline.")
            pending.append(frame)
            index += 1
            if len(pending) >= batch_size:
                flush()
        flush()
    finally:
        capture.release()
    columns = 3 if auxiliary_region_detector is not None else 2
    result = np.asarray(scores, dtype=np.float32).reshape(-1, columns)
    if len(result) != len(times):
        raise ValueError("The video ended before all visual evidence was decoded.")
    return result


def build_fusion_features(windows: np.ndarray, motion: np.ndarray, confirmation: np.ndarray, visual: np.ndarray):
    if len(windows) != len(motion) or len(windows) != len(visual):
        raise ValueError("Motion and image evidence must share a timeline.")
    past = np.asarray([np.concatenate((visual[max(0, index - 4):index + 1].mean(axis=0),
                                      visual[max(0, index - 4):index + 1].max(axis=0)))
                       for index in range(len(visual))], dtype=np.float32)
    candidate = np.column_stack((windows.reshape(len(windows), -1), motion, visual, past)).astype(np.float32)
    count = len(confirmation)
    if count == 0:
        return candidate, np.empty((0, confirmation_features(windows).shape[1] + 2 + 5 * visual.shape[1]), dtype=np.float32)
    future = np.asarray([np.concatenate((visual[index:index + FOLLOW_UP_STEPS + 1].mean(axis=0),
                                        visual[index:index + FOLLOW_UP_STEPS + 1].max(axis=0)))
                         for index in range(count)], dtype=np.float32)
    verifier = np.column_stack((confirmation_features(windows), motion[:count], confirmation,
                                visual[:count], past[:count], future)).astype(np.float32)
    return candidate, verifier


@torch.inference_mode()
def fusion_probabilities(head: FusionHead, features: np.ndarray, mean, scale, device="cpu") -> np.ndarray:
    head.eval()
    if not len(features):
        return np.empty(0, dtype=np.float32)
    matrix = torch.as_tensor(features, dtype=torch.float32, device=device)
    return torch.sigmoid(head((matrix - mean.to(device)) / scale.to(device))).flatten().cpu().numpy()


def load_fusion_checkpoint(checkpoint_path: Path, root: Path):
    """Load a fusion checkpoint and verify its original evidence files."""
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    paths = {name: root / value["path"] for name, value in checkpoint["evidence"].items()}
    for name, path in paths.items():
        if sha256(path) != checkpoint["evidence"][name]["sha256"]:
            raise ValueError(f"The fusion verifier requires its original {name} checkpoint.")
    return checkpoint, paths


def predict_fused(video: Path, tracking: dict, checkpoint_path: Path, root: Path, device: str = "cpu") -> Prediction:
    """Run a completed fusion checkpoint with its exact trained evidence models."""
    from ultralytics import YOLO
    from app.vision.detail_prediction import detailed_windows
    from app.vision.learned import AccidentClassifier, predict_windows
    from app.vision.learned_verification import IncidentVerifier, predict_confirmation

    checkpoint, paths = load_fusion_checkpoint(checkpoint_path, root)
    base_candidate = torch.load(paths["motion_candidate"], weights_only=True, map_location="cpu")
    base_verifier = torch.load(paths["motion_verifier"], weights_only=True, map_location="cpu")
    if base_candidate["tracking_image_size"] != tracking["tracking_image_size"] or base_candidate["time_basis"] != tracking["time_basis"]:
        raise ValueError("Fusion verification requires its trained detailed tracking profile.")
    candidate_model = AccidentClassifier()
    candidate_model.load_state_dict(base_candidate["model"])
    verifier_model = IncidentVerifier()
    verifier_model.load_state_dict(base_verifier["model"])
    times, windows = detailed_windows(video, tracking, include_partial_history=checkpoint.get("include_partial_history", False))
    motion = predict_windows(candidate_model, windows, base_candidate["mean"], base_candidate["scale"])
    confirmation = predict_confirmation(verifier_model, confirmation_features(windows), base_verifier["mean"], base_verifier["scale"])
    auxiliary = YOLO(str(paths["auxiliary_regions"])) if "auxiliary_regions" in paths else None
    visual = visual_scores(video, times, ImageEvidenceClassifier(paths["image"], device), YOLO(str(paths["regions"])), device,
                           auxiliary_region_detector=auxiliary)
    candidate_features, verification_features = build_fusion_features(windows, motion, confirmation, visual)
    heads = []
    for name, features in (("candidate", candidate_features), ("verifier", verification_features)):
        values = checkpoint[name]
        head = FusionHead(len(values["mean"])).to(device)
        head.load_state_dict(values["model"])
        heads.append(fusion_probabilities(head, features, values["mean"], values["scale"], device))
    candidate_scores, confirmation_scores = heads
    policy = checkpoint["policy"]
    candidate_threshold, confirmation_threshold = policy["thresholds"]
    events = confirm_events(times, candidate_scores, confirmation_scores, candidate_threshold, confirmation_threshold,
                            cooldown_seconds=policy["cooldown_seconds"], quiet_reset_steps=policy["quiet_reset_steps"])
    return Prediction(times, candidate_scores, confirmation_scores, candidate_threshold, confirmation_threshold, events)
