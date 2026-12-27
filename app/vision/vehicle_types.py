"""Classify the cropped vehicles associated with persistent ByteTrack identities."""

from pathlib import Path

import numpy as np
import torch
import cv2

from app.vision.image_evidence import IMAGE_SIZE, image_tensor
from app.vision.verification import Track


VEHICLE_TYPES = ("bus", "car", "motorcycle", "truck", "van")


class VehicleTypeClassifier:
    def __init__(self, weights: Path, device: str = "cpu") -> None:
        from ultralytics import YOLO

        classifier = YOLO(str(weights), task="classify")
        names = tuple(classifier.names[index] for index in range(len(classifier.names)))
        if names != VEHICLE_TYPES:
            raise ValueError("Expected the five-class ResQVision vehicle classifier.")
        self.image_size = int(classifier.ckpt.get("resqvision_image_size", IMAGE_SIZE))
        self.threshold = float(classifier.ckpt.get("resqvision_vehicle_threshold", 0.6))
        self.model = classifier.model.to(device).float().eval()
        self.device = device

    @torch.inference_mode()
    def predict(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.empty((0, len(VEHICLE_TYPES)), dtype=np.float32)
        batch = torch.stack([image_tensor(crop, self.image_size) for crop in crops]).to(self.device)
        probabilities, _ = self.model(batch)
        return probabilities.cpu().numpy()


class TrackTypeRefiner:
    """Aggregate visual evidence for each completed track in a recorded video."""

    def __init__(self, classifier: VehicleTypeClassifier) -> None:
        self.classifier = classifier
        self.last_sample = {}
        self.pending = []
        self.observations = {}
        self.observation_weights = {}

    def observe(self, frame: np.ndarray, tracks: list[Track], seconds: float, frame_index: int) -> None:
        height, width = frame.shape[:2]
        for track in tracks:
            if track.label not in VEHICLE_TYPES and track.label != "motorbike":
                continue
            if seconds - self.last_sample.get(track.id, -float("inf")) < 0.3:
                continue
            x1, y1, x2, y2 = (max(0, min(limit, round(value)))
                              for value, limit in zip(track.box, (width, height, width, height), strict=True))
            crop = frame[y1:y2, x1:x2]
            if min(crop.shape[:2]) < 16:
                continue
            # Larger crops and reliable detector boxes supply better vehicle-shape evidence.
            quality = min(1.0, (crop.shape[0] * crop.shape[1]) ** 0.5 / 80) * max(0.1, track.confidence)
            if max(crop.shape[:2]) > 384:
                scale = 384 / max(crop.shape[:2])
                crop = cv2.resize(crop, (round(crop.shape[1] * scale), round(crop.shape[0] * scale)), interpolation=cv2.INTER_AREA)
            key = (frame_index, track.id)
            self.pending.append((key, crop.copy()))
            self.observation_weights[key] = quality
            self.last_sample[track.id] = seconds
            if len(self.pending) == 32:
                self._flush()

    def _flush(self) -> None:
        if not self.pending:
            return
        predictions = self.classifier.predict([crop for _, crop in self.pending])
        self.observations.update({key: probability for (key, _), probability in zip(self.pending, predictions, strict=True)})
        self.pending.clear()

    def apply(self, frames: list[dict]) -> None:
        """Assign a stable type from the full recorded track, without changing its ID."""
        self._flush()
        totals, weights = {}, {}
        for key, probability in self.observations.items():
            identity = key[1]
            weight = self.observation_weights[key]
            totals[identity] = totals.get(identity, np.zeros(len(VEHICLE_TYPES))) + probability * weight
            weights[identity] = weights.get(identity, 0.0) + weight
        probabilities = {identity: total / weights[identity] for identity, total in totals.items()}
        for frame in frames:
            for track in frame["tracks"]:
                if track["detector_label"] not in (*VEHICLE_TYPES, "motorbike"):
                    continue
                identity = track["id"]
                probability = probabilities.get(identity)
                if probability is None:
                    track["label"] = "vehicle"
                    continue
                index = int(probability.argmax())
                confidence = float(probability[index])
                runner_up = int(np.argsort(probability)[-2])
                ambiguous_car_van = ({VEHICLE_TYPES[index], VEHICLE_TYPES[runner_up]} == {"car", "van"}
                                     and confidence - probability[runner_up] < 0.10)
                track["label"] = VEHICLE_TYPES[index] if confidence >= self.classifier.threshold and not ambiguous_car_van else "vehicle"
                track["type_confidence"] = confidence
