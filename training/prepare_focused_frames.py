"""Extract timestamp-labelled accident frames and cautious road-user pseudo-labels."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from app.vision.vehicle_types import VEHICLE_TYPES, VehicleTypeClassifier
from training.prepare_synthetic_detector import CLASS_TAGS


NAMES = list(CLASS_TAGS.values())


def save_image(path: Path, frame, maximum=960):
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frame.shape[:2]
    if max(height, width) > maximum:
        scale = maximum / max(height, width)
        frame = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90]):
        raise ValueError(f"Could not save {path}")


def get_frames(path, row, metadata):
    capture = cv2.VideoCapture(str(path))
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or count <= 0 or not np.isfinite(fps) or fps <= 0:
            raise ValueError("Unreadable video")
        if row["label"] == "accident":
            contact = min(count - 1, max(0, int(metadata[path.name]["accident_frame"])))
            selection = {contact: "accident", min(count - 1, contact + round(0.35 * fps)): "accident"}
            if contact >= 3.5 * fps:
                selection[contact - round(3 * fps)] = "normal"
        elif row["label"] == "normal":
            selection = {round((count - 1) * fraction): "normal" for fraction in (0.25, 0.75)}
        else:
            # These recordings have no reliable timestamp labels. Their frames
            # contribute to road-user pseudo-labels and the temporal event model.
            selection = {round((count - 1) * fraction): None for fraction in (0.2, 0.5, 0.8)}
        for index, label in sorted(selection.items()):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            success, frame = capture.read()
            if not success:
                # Some variable-frame-rate files fail random access near the end
                # even though sequential decoding can read the requested frame.
                capture.release()
                capture = cv2.VideoCapture(str(path))
                for _ in range(index):
                    if not capture.grab():
                        break
                success, frame = capture.read()
                if not success or int(capture.get(cv2.CAP_PROP_POS_FRAMES)) != index + 1:
                    raise ValueError(f"Could not decode frame {index}")
            yield index, label, frame
    finally:
        capture.release()


def pseudo_labels(frame, detector, classifier, device, stem, destination):
    prediction = detector.predict(frame, imgsz=960, device=device, conf=0.25, verbose=False,
                                  classes=[index for index, name in detector.names.items() if name in NAMES])[0]
    height, width = frame.shape[:2]
    boxes = prediction.boxes.cpu().numpy()
    trusted = []
    for index, (box, score, category) in enumerate(zip(boxes.xyxy, boxes.conf, boxes.cls, strict=True)):
        if score < 0.65:
            continue
        x1, y1, x2, y2 = map(float, box)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
        if min(x2 - x1, y2 - y1) < 12:
            continue
        label = prediction.names[int(category)]
        trusted.append((index, label, (x1, y1, x2, y2)))
    # Avoid training on very incomplete pseudo-annotations in crowded scenes.
    if not trusted or len(trusted) < len(boxes) * 0.5:
        return 0, 0
    crop_items = []
    for index, label, (x1, y1, x2, y2) in trusted:
        if label in VEHICLE_TYPES and min(x2 - x1, y2 - y1) >= 24:
            crop = frame[int(y1):int(y2), int(x1):int(x2)]
            crop_items.append((index, label, crop))
    refined = {}
    if crop_items:
        probabilities = classifier.predict([item[2] for item in crop_items])
        for (index, original, crop), scores in zip(crop_items, probabilities, strict=True):
            rank = scores.argsort()
            label = VEHICLE_TYPES[int(rank[-1])]
            if scores[rank[-1]] >= 0.90 and scores[rank[-1]] - scores[rank[-2]] >= 0.25 and (label == original or {label, original} <= {"car", "van", "truck"}):
                refined[index] = label
                save_image(destination / "vehicle-crops/train" / label / f"{stem}_{index}.jpg", crop, 384)
    lines = []
    for index, original, (x1, y1, x2, y2) in trusted:
        label = refined.get(index, original)
        normalized = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height)
        lines.append(f"{NAMES.index(label)} " + " ".join(f"{value:.7f}" for value in normalized))
    save_image(destination / "detector/images/train" / f"{stem}.jpg", frame)
    labels = destination / "detector/labels/train" / f"{stem}.txt"
    labels.parent.mkdir(parents=True, exist_ok=True)
    labels.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(trusted), len(refined)


def prepare(manifest: Path, metadata_file: Path, destination: Path, synthetic: Path, device: str):
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    with metadata_file.open(encoding="utf-8-sig", newline="") as file:
        metadata = {Path(row["path"]).name: row for row in csv.DictReader(file)}
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    destination = destination.resolve()
    markers = destination / "processed"
    markers.mkdir(parents=True, exist_ok=True)
    detector = YOLO("models/yolo11n.pt")
    classifier = VehicleTypeClassifier(Path("models/vehicle-types-gpu-v1.pt"), device=device)
    totals = Counter()
    failures = []
    for index, row in enumerate(rows, 1):
        path = Path(row["path"])
        key = hashlib.sha256(str(path).encode()).hexdigest()[:24]
        marker = markers / f"{key}.json"
        if marker.is_file():
            totals.update(json.loads(marker.read_text(encoding="utf-8")))
            continue
        split = "val" if row["split"] == "validation" else row["split"]
        counts = Counter()
        try:
            for frame_number, label, frame in get_frames(path, row, metadata):
                stem = f"{key}_{frame_number:06d}"
                if label:
                    save_image(destination / "accident-images" / split / label / f"{stem}.jpg", frame, 640)
                    counts[f"image_{split}_{label}"] += 1
                elif row["label"] == "weak_accident":
                    save_image(destination / "weak-images" / split / key / f"{stem}.jpg", frame, 640)
                    counts[f"weak_image_{split}"] += 1
                if split == "train":
                    boxes, crops = pseudo_labels(frame, detector, classifier, device, stem, destination)
                    counts["pseudo_boxes"] += boxes
                    counts["pseudo_vehicle_crops"] += crops
                    counts["pseudo_frames"] += int(boxes > 0)
            marker.write_text(json.dumps(dict(counts)), encoding="utf-8")
            totals.update(counts)
        except (ValueError, KeyError) as error:
            failures.append({"path": str(path), "reason": str(error)})
        if index % 50 == 0 or index == len(rows):
            print(f"[{index}/{len(rows)}] {dict(totals)}; failed: {len(failures)}", flush=True)
    # Authentic synthetic boxes support the detector; pseudo-labels are training-only.
    synthetic = synthetic.resolve()
    config = {"path": destination.as_posix(), "train": [(destination / "detector/images/train").as_posix(), (synthetic / "images/train").as_posix()],
              "val": (synthetic / "images/val").as_posix(), "test": (synthetic / "images/test").as_posix(), "names": NAMES}
    (destination / "detector.yaml").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (destination / "preparation.json").write_text(json.dumps({"recordings": len(rows), "counts": dict(totals), "failures": failures}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--synthetic", type=Path, default=Path("data/synthetic-detector-v1"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    prepare(args.manifest, args.metadata, args.destination, args.synthetic, args.device)
