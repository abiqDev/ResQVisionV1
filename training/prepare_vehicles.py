"""Download annotated Open Images vehicle crops for a five-class tracking classifier."""

import argparse
import csv
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np


CLASSES = ("bus", "car", "motorcycle", "truck", "van")


def overlap(first, second):
    x1, y1, x2, y2 = first
    a1, b1, a2, b2 = second
    intersection = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    union = (x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - intersection
    return intersection / union if union else 0


def read_candidates(metadata: Path, subset: str):
    with (metadata / "classes.csv").open(encoding="utf-8") as file:
        names = {mid: name.lower() for mid, name in csv.reader(file) if name.lower() in CLASSES}
    if set(names.values()) != set(CLASSES):
        raise ValueError("Open Images metadata is missing a requested vehicle category.")
    grouped = defaultdict(list)
    with (metadata / f"{subset}-boxes.csv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            label = names.get(row["LabelName"])
            if not label or any(row[key] == "1" for key in ("IsGroupOf", "IsDepiction", "IsInside")):
                continue
            box = tuple(float(row[key]) for key in ("XMin", "YMin", "XMax", "YMax"))
            if box[2] - box[0] < 0.04 or box[3] - box[1] < 0.04:
                continue
            grouped[row["ImageID"]].append((label, box))
    result = defaultdict(list)
    for image_id, boxes in grouped.items():
        for label, box in boxes:
            conflicting = [other for other, coords in boxes if other != label and overlap(box, coords) >= 0.75]
            if conflicting and (label == "car" or any(other != "car" for other in conflicting)):
                continue
            result[label].append((image_id, label, box))
    return result


def crop_image(item, subset, target: Path):
    image_id, label, box = item
    url = f"https://s3.amazonaws.com/open-images-dataset/{subset}/{image_id}.jpg"
    destination = target / label / f"{image_id}.jpg"
    try:
        with urlopen(url, timeout=15) as response:
            data = response.read(12 * 1024 * 1024 + 1)
        if len(data) > 12 * 1024 * 1024:
            return None
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return None
        h, w = image.shape[:2]
        x1, y1, x2, y2 = (round(value * scale) for value, scale in zip(box, (w, h, w, h), strict=True))
        crop = image[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
        if min(crop.shape[:2]) < 24:
            return None
        if max(crop.shape[:2]) > 384:
            scale = 384 / max(crop.shape[:2])
            crop = cv2.resize(crop, (round(crop.shape[1] * scale), round(crop.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(destination), crop):
            return None
        return (target.name, label, image_id, subset, *box, str(destination.relative_to(target.parent)), url)
    except (OSError, ValueError, cv2.error):
        return None


def prepare(metadata: Path, output: Path, train_count: int, validation_count: int, test_count: int, workers: int, seed: int):
    output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    # Open Images source test images are the training/validation pool; the official validation images are held out.
    pools = {subset: read_candidates(metadata, subset) for subset in ("test", "validation")}
    used = set()
    rows = []
    counts = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for split, subset, count in (("train", "test", train_count), ("val", "test", validation_count), ("test", "validation", test_count)):
            counts[split] = {}
            # Reserve the rare categories before choosing cars, which have the most examples.
            for label in ("bus", "van", "motorcycle", "truck", "car"):
                target = output / split
                (target / label).mkdir(parents=True, exist_ok=True)
                candidates = sorted(pools[subset][label])
                rng.shuffle(candidates)
                successful = 0
                attempted = 0
                while candidates and successful < count and attempted < count * 3:
                    batch = []
                    while candidates and len(batch) < min(24, count - successful):
                        item = candidates.pop()
                        if item[0] not in used:
                            used.add(item[0])
                            batch.append(item)
                    attempted += len(batch)
                    for row in executor.map(lambda item: crop_image(item, subset, target), batch):
                        if row is not None:
                            rows.append(row)
                            successful += 1
                    if not batch:
                        break
                counts[split][label] = successful
                print(f"{split} {label}: {successful}/{count} crops", flush=True)
                if successful < 10:
                    raise ValueError(f"Insufficient downloaded {label} images in {split}; check dataset access.")
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "label", "image_id", "source_subset", "xmin", "ymin", "xmax", "ymax", "crop", "source_url"])
        writer.writerows(rows)
    summary = {"dataset": "Open Images V5", "source": "https://storage.googleapis.com/openimages/web/download_v5.html",
               "seed": seed, "counts": counts, "total_crops": len(rows)}
    (output / "preparation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if any(counts[split][label] < 10 for split in counts for label in CLASSES):
        raise ValueError("Insufficient downloaded images in one or more categories.")
    return summary


def prepare_extra_training(metadata: Path, existing_manifest: Path, output: Path, workers: int, seed: int):
    """Collect additional hard vehicle categories without reusing any evaluation images."""
    with existing_manifest.open(encoding="utf-8", newline="") as file:
        used = {row["image_id"] for row in csv.DictReader(file)}
    pools = read_candidates(metadata, "test")
    output.mkdir(parents=True, exist_ok=False)
    rng = random.Random(seed)
    rows = []
    counts = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for label, target_count in (("van", 100), ("truck", 60), ("car", 100)):
            target = output / "train"
            (target / label).mkdir(parents=True)
            candidates = sorted(item for item in pools[label] if item[0] not in used)
            rng.shuffle(candidates)
            successful = attempted = 0
            while candidates and successful < target_count and attempted < 3 * target_count:
                batch = []
                while candidates and len(batch) < min(24, target_count - successful):
                    item = candidates.pop()
                    if item[0] not in used:
                        used.add(item[0])
                        batch.append(item)
                attempted += len(batch)
                for row in executor.map(lambda item: crop_image(item, "test", target), batch):
                    if row is not None:
                        rows.append(row)
                        successful += 1
                if not batch:
                    break
            counts[label] = successful
            print(f"Additional training {label}: {successful}/{target_count}", flush=True)
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "label", "image_id", "source_subset", "xmin", "ymin", "xmax", "ymax", "crop", "source_url"])
        writer.writerows(rows)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train", type=int, default=120)
    parser.add_argument("--val", type=int, default=25)
    parser.add_argument("--test", type=int, default=35)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=307895)
    parser.add_argument("--extra-training-from", type=Path, help="Existing image manifest to exclude; download additional car/van/truck training crops only.")
    args = parser.parse_args()
    if args.extra_training_from:
        print(json.dumps(prepare_extra_training(args.metadata, args.extra_training_from, args.output, args.workers, args.seed), indent=2))
    else:
        print(json.dumps(prepare(args.metadata, args.output, args.train, args.val, args.test, args.workers, args.seed), indent=2))
