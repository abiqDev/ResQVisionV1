"""Prepare scene classification images and true accident-region annotations."""

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from training.prepare_images import Image, choose_splits, prepare as prepare_images


ACCIDENT_TAGS = {1, 2, 3, 5, 6, 7, 8}
SPLIT_RANK = {"train": 0, "val": 1, "test": 2}


def image_id(path: Path) -> int:
    match = re.match(r"img_(\d+)", path.stem)
    if not match:
        raise ValueError(f"Unexpected dataset4 image name: {path.name}")
    return int(match.group(1))


def accident_boxes(labels: Path) -> list[str]:
    boxes = []
    for line in labels.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        category, *values = line.split()
        category = int(category)
        if not 0 <= category <= 9 or len(values) != 4:
            raise ValueError(f"Invalid annotation: {labels}")
        if category not in ACCIDENT_TAGS:
            continue
        x, y, width, height = map(float, values)
        x1, x2 = max(0.0, x - width / 2), min(1.0, x + width / 2)
        y1, y2 = max(0.0, y - height / 2), min(1.0, y + height / 2)
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Degenerate accident box: {labels}")
        boxes.append(f"0 {(x1 + x2) / 2:.8f} {(y1 + y2) / 2:.8f} {x2 - x1:.8f} {y2 - y1:.8f}")
    return boxes


def prepare_regions(source: Path, output: Path):
    originals = defaultdict(list)
    for split in ("train", "valid"):
        for path in sorted((source / split / "images").glob("*.jpg")):
            labels = source / split / "labels" / f"{path.stem}.txt"
            originals[image_id(path)].append((path, accident_boxes(labels)))
    # Roboflow augmentation variants share the original number. Nearby numbered
    # frames are grouped as well because the source video IDs are unavailable.
    reserved = {image_id(path) // 50 for path in (source / "test/images").glob("*/*.jpg")}
    records = []
    for identifier, items in originals.items():
        group = str(identifier // 50)
        if identifier // 50 not in reserved:
            records.append(Image(items[0][0], "accident" if any(boxes for _, boxes in items) else "normal", group, "", 0))
    groups = {record.group: record.group for record in records}
    splits = choose_splits(records, groups, 307895)
    splits.update({str(group): "test" for group in reserved})
    counts = Counter()
    scene_rows = []
    for identifier, items in sorted(originals.items()):
        split = splits[str(identifier // 50)]
        has_accident = any(boxes for _, boxes in items)
        eligible = [(path, boxes) for path, boxes in items if boxes or not has_accident]
        # Evaluate one image per original ID, while retaining augmentation variants
        # for training. Prefer the original validation image when available.
        if split != "train":
            eligible = sorted(eligible, key=lambda item: (item[0].parent.parent.name != "valid", item[0].name))[:1]
        for path, boxes in eligible:
            key = hashlib.sha256(str(path).encode()).hexdigest()[:24]
            image = output / "images" / split / f"{key}.jpg"
            label = output / "labels" / split / f"{key}.txt"
            image.parent.mkdir(parents=True, exist_ok=True)
            label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, image)
            label.write_text("\n".join(boxes) + ("\n" if boxes else ""), encoding="utf-8")
            scene_label = "accident" if boxes else "normal"
            counts[(split, scene_label)] += 1
            scene_rows.append(("dataset4", split, scene_label, image))
    config = {"path": output.resolve().as_posix(), "train": "images/train", "val": "images/val", "test": "images/test", "names": ["accident"]}
    (output / "dataset.yaml").write_text(json.dumps(config, indent=2), encoding="utf-8")
    for label_folder, label in (("Accident", "accident"), ("Non Accident", "normal")):
        scene_rows.extend(("dataset4test", "test", label, path) for path in sorted((source / "test/images" / label_folder).glob("*.jpg")))
    return scene_rows, {"original_ids": len(originals), "boxed_image_counts": {"/".join(key): value for key, value in sorted(counts.items())},
                        "group_splits": splits}


def prepare(dataset3: Path, dataset4: Path, destination: Path):
    if (destination / "preparation.json").is_file():
        raise FileExistsError(f"Prepared dataset already exists: {destination}")
    destination.mkdir(parents=True, exist_ok=True)
    cleaned = destination / "dataset3-clean"
    if not (cleaned / "preparation.json").is_file():
        prepare_images(dataset3, cleaned)
    rows, region_report = prepare_regions(dataset4, destination / "regions")
    for source, base in (("dataset3", cleaned), ("video", Path("data/focused-real-frames/accident-images"))):
        for split in ("train", "val", "test"):
            for label in ("accident", "normal"):
                rows.extend((source, split, label, path) for path in sorted((base / split / label).glob("*.jpg")))
    # Exact duplicate images cannot cross partitions or retain conflicting labels.
    # Preserve held-out copies when an identical image also occurs in training.
    digests = defaultdict(list)
    for row in rows:
        digest = hashlib.sha256(row[3].read_bytes()).hexdigest()
        digests[digest].append(row)
    scene_counts = Counter()
    conflicts, duplicates = 0, 0
    with (destination / "image-manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("source", "split", "label", "original", "image", "sha256"))
        for digest, group in digests.items():
            if len({row[2] for row in group}) > 1:
                conflicts += len(group)
                continue
            source, split, label, path = max(group, key=lambda row: (SPLIT_RANK[row[1]], row[0] == "video"))
            duplicates += len(group) - 1
            target = destination / "images" / split / label / f"{source}_{digest[:24]}.jpg"
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            scene_counts[(source, split, label)] += 1
            writer.writerow((source, split, label, str(path), str(target.relative_to(destination)), digest))
    report = {"dataset3": str(dataset3), "dataset4": str(dataset4), "regions": region_report,
              "scene_counts": {"/".join(key): value for key, value in sorted(scene_counts.items())},
              "duplicate_images_removed": duplicates, "conflicting_labels_removed": conflicts}
    (destination / "preparation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({**report, "regions": {key: value for key, value in region_report.items() if key != "group_splits"}}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset3", type=Path)
    parser.add_argument("dataset4", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    prepare(args.dataset3, args.dataset4, args.destination)
