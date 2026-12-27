"""Temporal accident inference from the same detailed tracking observations shown in review."""

import hashlib
from collections import deque
from math import floor, isfinite
from pathlib import Path

import cv2
import numpy as np
import torch

from app.vision.learned import AccidentClassifier, MotionFeatures, SAMPLE_FPS, WINDOW_STEPS, predict_windows
from app.vision.frame_clock import FrameClock
from app.vision.learned_verification import IncidentVerifier, confirmation_features, confirm_events, predict_confirmation
from app.vision.prediction import Prediction
from app.vision.verification import Track


def pad_motion_history(history: np.ndarray) -> np.ndarray:
    """Represent missing pre-video history with the earliest observed motion features."""
    missing = WINDOW_STEPS - len(history)
    if missing < 0 or len(history) == 0:
        raise ValueError("Expected between one and ten observed motion samples.")
    return np.concatenate((np.repeat(history[:1], missing, axis=0), history), axis=0) if missing else history


def detailed_windows(video: Path, tracking: dict, include_partial_history: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Extract the trained five-Hz motion features from observed detailed track boxes."""
    capture = cv2.VideoCapture(str(video))
    observations = tracking["frames"]
    feature_extractor = MotionFeatures()
    history = deque(maxlen=WINDOW_STEPS)
    times, windows = [], []
    track_index = 0
    next_sample = 0.0
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not isfinite(fps) or fps < SAMPLE_FPS:
            raise ValueError("Invalid video frame rate for detailed motion features.")
        clock = FrameClock(fps)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            seconds = clock.time(capture.get(cv2.CAP_PROP_POS_MSEC))
            if seconds + 1e-9 < next_sample:
                continue
            next_sample = (floor((seconds + 1e-9) * SAMPLE_FPS) + 1) / SAMPLE_FPS
            while track_index + 1 < len(observations) and observations[track_index + 1]["time"] <= seconds + 0.0001:
                track_index += 1
            height, width = frame.shape[:2]
            sample = observations[track_index]
            tracks = [Track(track["id"], track.get("detector_label", track["label"]),
                            tuple(value * scale for value, scale in zip(track["box"], (width, height, width, height), strict=True)),
                            track["confidence"]) for track in sample["tracks"]] if abs(seconds - sample["time"]) <= 0.2 else []
            history.append(feature_extractor.update(frame, tracks, seconds))
            if len(history) == WINDOW_STEPS or include_partial_history:
                times.append(seconds)
                window = np.stack(history)
                windows.append(pad_motion_history(window) if include_partial_history else window)
    finally:
        capture.release()
    if not windows:
        raise ValueError("Clip is too short for a detailed temporal window.")
    return np.asarray(times), np.asarray(windows, dtype=np.float32)


def predict_detail(video: Path, tracking: dict, weights: Path, candidate_path: Path, verifier_path: Path) -> Prediction:
    candidate = torch.load(candidate_path, weights_only=True, map_location="cpu")
    verification = torch.load(verifier_path, weights_only=True, map_location="cpu")
    with weights.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != candidate["detector_sha256"]:
            raise ValueError("Detailed verifier requires its trained detector weights.")
    with candidate_path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != verification["candidate_sha256"]:
            raise ValueError("Detailed verifier requires its trained temporal candidate checkpoint.")
    if candidate["tracking_image_size"] != tracking["tracking_image_size"]:
        raise ValueError("Detailed verifier requires its trained tracking resolution.")
    if candidate.get("time_basis") != tracking.get("time_basis"):
        raise ValueError("Detailed verifier requires its trained video timestamp basis.")
    classifier = AccidentClassifier()
    classifier.load_state_dict(candidate["model"])
    verifier = IncidentVerifier()
    verifier.load_state_dict(verification["model"])
    times, windows = detailed_windows(video, tracking)
    probabilities = predict_windows(classifier, windows, candidate["mean"], candidate["scale"])
    confirmation = predict_confirmation(verifier, confirmation_features(windows), verification["mean"], verification["scale"])
    candidate_threshold, confirmation_threshold = verification["thresholds"]
    events = confirm_events(times, probabilities, confirmation, candidate_threshold, confirmation_threshold,
                            cooldown_seconds=verification["cooldown_seconds"], quiet_reset_steps=verification["quiet_reset_steps"])
    return Prediction(times, probabilities, confirmation, candidate_threshold, confirmation_threshold, events)
