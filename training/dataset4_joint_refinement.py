"""Train real accident localization with Dataset4 box replay and focused zoom crops."""

import argparse
import hashlib
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from training.prepare_incident_focus import image_id
from training.prepare_video_refinement import link


SOURCE = Path.home() / "Downloads/dataset4/data"
RUN = Path("data/dataset4-joint-refinement-v1")
DATASET4 = Path("data/incident-focus-corpus-v1/regions")
REAL = Path("data/real-accident-regions-v1")
HIGH_RES = Path("data/video-refinement-v2/regions")
START = Path("data/incident-real-refinement-v1/region-detector/weights/best.pt")


def boxes(path):
    return [tuple(map(float, line.split()[1:])) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_labels(path, annotations):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join("0 " + " ".join(f"{value:.8f}" for value in box) + "\n" for box in annotations), encoding="utf-8")


def zoom(frame, annotations, focus):
    """Crop around a small labelled object, transforming every intersecting box."""
    x, y, w, h = focus
    scale = max(0.32, 2.8 * max(w, h))
    if scale >= 0.8:
        return None
    height, width = frame.shape[:2]
    crop_w, crop_h = round(width * scale), round(height * scale)
    if crop_w < 32 or crop_h < 32:
        return None
    left = min(width - crop_w, max(0, round(x * width - crop_w / 2)))
    top = min(height - crop_h, max(0, round(y * height - crop_h / 2)))
    right, bottom = left + crop_w, top + crop_h
    transformed = []
    for bx, by, bw, bh in annotations:
        x1, y1 = max(left, (bx - bw / 2) * width), max(top, (by - bh / 2) * height)
        x2, y2 = min(right, (bx + bw / 2) * width), min(bottom, (by + bh / 2) * height)
        if x2 > x1 and y2 > y1:
            transformed.append(((x1 + x2 - 2 * left) / (2 * crop_w), (y1 + y2 - 2 * top) / (2 * crop_h),
                                (x2 - x1) / crop_w, (y2 - y1) / crop_h))
    return frame[top:bottom, left:right], transformed


def normal_focus(label_path):
    choices = []
    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            category, *coordinates = line.split()
            if int(category) in (0, 4, 9):
                values = tuple(map(float, coordinates))
                if 0.0005 <= values[2] * values[3] <= 0.07:
                    choices.append(values)
    return max(choices, key=lambda box: box[2] * box[3]) if choices else None


def prepare():
    report_path = RUN / "preparation.json"
    if report_path.is_file():
        return json.loads(report_path.read_text(encoding="utf-8"))
    output = RUN / "corpus"
    images, labels = output / "images/train", output / "labels/train"
    counts = Counter()

    def add(path, annotations, source, key, focus=None):
        image_path = images / f"{source}_{key}.jpg"
        link(path, image_path)
        write_labels(labels / f"{image_path.stem}.txt", annotations)
        counts[f"{source}/{'accident' if annotations else 'normal'}"] += 1
        if focus is None:
            return
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Unreadable image: {path}")
        sample = zoom(frame, annotations, focus)
        if sample is None:
            return
        cropped, mapped = sample
        if annotations and not mapped:
            raise ValueError(f"A positive crop lost its collision annotation: {path}")
        target = images / f"{source}_{key}_zoom.jpg"
        if not cv2.imwrite(str(target), cropped, [cv2.IMWRITE_JPEG_QUALITY, 94]):
            raise OSError(f"Could not save {target}")
        write_labels(labels / f"{target.stem}.txt", mapped)
        counts[f"{source}/zoom_{'accident' if mapped else 'normal'}"] += 1

    metadata = json.loads(Path("data/incident-focus-corpus-v1/preparation.json").read_text(encoding="utf-8"))
    group_splits = metadata["regions"]["group_splits"]
    raw = defaultdict(list)
    for split in ("train", "valid"):
        for path in sorted((SOURCE / split / "images").glob("*.jpg")):
            identifier = image_id(path)
            if group_splits.get(str(identifier // 50)) != "train":
                continue
            key = hashlib.sha256(str(path).encode()).hexdigest()[:24]
            label = DATASET4 / "labels/train" / f"{key}.txt"
            if label.is_file():
                annotations = boxes(label)
                raw[identifier].append((path, annotations, key))
    print(f"Dataset4: {len(raw)} independent original image IDs from training groups.", flush=True)
    if not raw:
        raise ValueError("Dataset4 does not match the previously prepared training split.")
    for index, (identifier, options) in enumerate(sorted(raw.items()), 1):
        # Retain a single augmentation variant per original ID. Prefer positive
        # boxes and a native validation-source image if available in this group.
        path, annotations, key = max(options, key=lambda item: (bool(item[1]), item[0].parent.parent.name == "valid", len(item[1])))
        focus = min(annotations, key=lambda box: box[2] * box[3]) if annotations else normal_focus(path.parent.parent / "labels" / f"{path.stem}.txt")
        add(path, annotations, "dataset4", key, focus)
        if index % 250 == 0:
            print(f"Dataset4 crops [{index}/{len(raw)}]", flush=True)

    true_real = sorted((REAL / "labels/train").glob("*.txt"))
    for index, label in enumerate(true_real, 1):
        path = HIGH_RES / "images/train" / f"{label.stem}.jpg"
        if not path.is_file():
            path = REAL / "images/train" / f"{label.stem}.jpg"
        annotations = boxes(label)
        focus = min(annotations, key=lambda box: box[2] * box[3]) if annotations else None
        add(path, annotations, "real", label.stem, focus)
        if index % 500 == 0:
            print(f"Real video frames [{index}/{len(true_real)}]", flush=True)
    # Sample added pre-impact/normal frames to preserve a useful positive balance.
    known = {label.stem for label in true_real}
    extra = [label for label in sorted((HIGH_RES / "labels/train").glob("*.txt")) if label.stem not in known]
    rng = random.Random(307895)
    for label in rng.sample(extra, min(1000, len(extra))):
        annotations = boxes(label)
        if annotations:
            raise ValueError("An additional background frame unexpectedly contains a collision box.")
        add(HIGH_RES / "images/train" / f"{label.stem}.jpg", annotations, "real_extra", label.stem)
    config = {"path": output.resolve().as_posix(), "train": "images/train", "val": (REAL / "images/val").resolve().as_posix(),
              "test": (REAL / "images/test").resolve().as_posix(), "names": ["accident"]}
    (output / "dataset.yaml").write_text(json.dumps(config, indent=2), encoding="utf-8")
    report = {"dataset4_training_original_ids": len(raw), "counts": dict(counts), "total_training_images": sum(counts.values()),
              "real_validation_images": len(list((REAL / "images/val").glob("*.jpg"))),
              "original_validation_groups_preserved": True}
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def train_regions(epochs, size):
    import torch
    from ultralytics import YOLO, settings

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this run.")
    settings.update({"sync": False})
    report_path = RUN / "region-metrics.json"
    if report_path.is_file():
        return json.loads(report_path.read_text(encoding="utf-8"))
    config = RUN / "corpus/dataset.yaml"
    best, last = (RUN / "region-detector/weights" / f"{name}.pt" for name in ("best", "last"))

    def evaluate(weights):
        metrics = {}
        for source, dataset in (("real", REAL / "dataset.yaml"), ("dataset4", DATASET4 / "dataset.yaml")):
            for split in ("val", "test"):
                result = YOLO(str(weights)).val(data=str(dataset.resolve()), split=split, imgsz=size, batch=6, workers=0,
                                               device=0, plots=False, project=str(RUN.resolve()),
                                               name=f"{weights.parent.parent.parent.name}-{source}-{split}", exist_ok=True)
                metrics[f"{source}/{split}"] = {key: float(value) for key, value in result.results_dict.items()}
        return metrics

    baseline_path = RUN / "baseline.json"
    if baseline_path.is_file():
        before = json.loads(baseline_path.read_text(encoding="utf-8"))
    else:
        print("Evaluating current detector on both unchanged test domains.", flush=True)
        before = evaluate(START)
        baseline_path.write_text(json.dumps(before, indent=2), encoding="utf-8")
    print(f"Joint Dataset4 + real-region GPU training at {size}px", flush=True)
    if last.is_file():
        checkpoint = torch.load(last, map_location="cpu", weights_only=False)
        if checkpoint.get("optimizer") is not None:
            YOLO(str(last)).train(resume=True, device=0)
    else:
        YOLO(str(START)).train(data=str(config.resolve()), device=0, epochs=epochs, imgsz=size, batch=6, workers=0,
            amp=True, optimizer="AdamW", lr0=0.0008, mosaic=0.3, close_mosaic=4, scale=0.35,
            project=str(RUN.resolve()), name="region-detector", exist_ok=True, seed=307895, patience=7)
    after = evaluate(best)
    report = {"device": "cuda:0", "image_size": size, "before": before, "after": after, "checkpoint": str(best),
              "validation_improved": after["real/val"]["metrics/mAP50(B)"] > before["real/val"]["metrics/mAP50(B)"]}
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--image-size", type=int, default=960)
    args = parser.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    prepare()
    report = train_regions(args.epochs, args.image_size)
    if report["validation_improved"] and not (RUN / "fusion/metrics.json").exists():
        from training.train_annotated_incidents import ANNOTATIONS, prepare_annotations

        manifest = RUN / "manifest.csv"
        if not manifest.is_file():
            prepare_annotations(ANNOTATIONS, manifest)
        print("Real validation improved; retraining incident verification with the annotated impact manifest.", flush=True)
        subprocess.run([sys.executable, "-u", "-m", "training.train_incident_fusion", "--images", "models/accident-image-incident-focus-gpu-v1.pt",
                        "--regions", report["checkpoint"], "--manifest", str(manifest), "--report-dir", str(RUN / "fusion"),
                        "--output", "models/incident-fusion-dataset4-joint-v1.pt"], check=True)
    print("Dataset4 joint refinement experiment finished.", flush=True)


if __name__ == "__main__":
    main()
