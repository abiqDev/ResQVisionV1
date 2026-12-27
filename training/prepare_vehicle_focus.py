"""Prepare independent vehicle splits from the newly supplied class folders."""

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from app.vision.vehicle_types import VEHICLE_TYPES
from training.prepare_images import Image, assign_groups, choose_splits, source_group


RASTER_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def decode(path: Path):
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def record(path: Path, label: str, group: str) -> Image:
    frame = decode(path)
    if frame is None or min(frame.shape[:2]) < 12:
        raise ValueError("Unreadable or too-small raster image")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    coefficients = cv2.dct(cv2.resize(gray, (32, 32)).astype(np.float32))[:8, :8].flatten()[1:]
    bits = coefficients > np.median(coefficients)
    return Image(path, label, group, hashlib.sha256(path.read_bytes()).hexdigest(),
                 int.from_bytes(np.packbits(bits).tobytes(), "big"))


def prepare(source: Path, output: Path, seed: int = 307895):
    if (output / "preparation.json").is_file():
        raise FileExistsError(f"Prepared dataset already exists: {output}")
    output.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    rows = []
    prior = []
    prior_digests = set()
    skipped = []

    # Preserve the existing fixed validation and test crops for a fair comparison.
    for base, prefix, splits in ((Path("data/vehicle-crops-v1"), "prior", ("test", "val", "train")),
                                 (Path("data/vehicle-extra-v2"), "extra", ("train",)),
                                 (Path("data/vehicle-corrections-v2"), "correction", ("train",))):
        for split in splits:
            for label in VEHICLE_TYPES:
                for path in sorted((base / split / label).glob("*.jpg")):
                    item = record(path, label, f"{prefix}:{path.stem}")
                    if item.digest in prior_digests:
                        if split == "train":
                            skipped.append({"path": str(path), "reason": "Duplicate prior image"})
                            continue
                    prior_digests.add(item.digest)
                    prior.append(item)
                    destination = output / split / label / f"{prefix}_{item.digest[:24]}.jpg"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, destination)
                    counts[(prefix, split, label)] += 1
                    rows.append((prefix, split, label, str(path), str(destination.relative_to(output)), item.digest))

    incoming = []
    for label in ("bus", "car", "motorcycle", "truck"):
        folder = source / label
        if not folder.is_dir():
            raise ValueError(f"Missing vehicle class: {folder}")
        for path in sorted(folder.iterdir()):
            if not path.is_file():
                continue
            if path.suffix.lower() not in RASTER_SUFFIXES:
                skipped.append({"path": str(path), "reason": "Unsupported non-raster image"})
                continue
            try:
                item = record(path, label, f"new:{source_group(path)}")
            except (ValueError, OSError, cv2.error) as error:
                skipped.append({"path": str(path), "reason": str(error)})
                continue
            if item.digest in prior_digests or any((item.perceptual_hash ^ other.perceptual_hash).bit_count() <= 4 for other in prior):
                skipped.append({"path": str(path), "reason": "Matches or closely resembles an existing labeled crop"})
                continue
            incoming.append(item)

    groups, unique, conflicts, duplicates = assign_groups(incoming)
    splits = choose_splits(unique, groups, seed)
    for item in unique:
        split = splits[groups[item.group]]
        frame = decode(item.path)
        height, width = frame.shape[:2]
        if max(height, width) > 640:
            scale = 640 / max(height, width)
            frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
        destination = output / split / item.label / f"new_{item.digest[:24]}.jpg"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise ValueError(f"Could not save prepared vehicle image: {destination}")
        counts[("new", split, item.label)] += 1
        rows.append(("new", split, item.label, str(item.path), str(destination.relative_to(output)), item.digest))

    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("source", "split", "label", "original", "image", "sha256"))
        writer.writerows(rows)
    report = {"source": str(source), "new_unique_images": len(unique), "duplicate_new_images_removed": duplicates,
              "conflicting_new_labels_removed": conflicts, "skipped": skipped,
              "counts": {"/".join(key): value for key, value in sorted(counts.items())}}
    (output / "preparation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "skipped"}, indent=2), flush=True)
    print(f"Skipped {len(skipped)} unsupported, unreadable, or overlapping images.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
