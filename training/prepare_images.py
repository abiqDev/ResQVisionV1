"""Prepare leakage-resistant image classification splits from dataset3."""

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Image:
    path: Path
    label: str
    group: str
    digest: str
    perceptual_hash: int


def source_group(path: Path) -> str:
    # The supplied names use recording prefixes such as test10_22 and acc1 (4).
    return re.sub(r"(?:[ _-]?\(\d+\)|_\d+)$", "", path.stem).lower()


def scan_images(root: Path) -> list[Image]:
    records = []
    for split in ("train", "val", "test"):
        for class_name, label in (("Accident", "accident"), ("Non Accident", "normal")):
            folder = root / split / class_name
            if not folder.is_dir():
                raise ValueError(f"Missing image folder: {folder}")
            for path in sorted(folder.glob("*.jpg")):
                image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise ValueError(f"Unreadable image: {path}")
                coefficients = cv2.dct(cv2.resize(image, (32, 32)).astype(np.float32))[:8, :8].flatten()[1:]
                bits = coefficients > np.median(coefficients)
                perceptual_hash = int.from_bytes(np.packbits(bits).tobytes(), "big")
                records.append(Image(path, label, source_group(path), hashlib.sha256(path.read_bytes()).hexdigest(), perceptual_hash))
    return records


def assign_groups(records: list[Image]) -> tuple[dict[str, str], list[Image], int, int]:
    parents = {record.group: record.group for record in records}

    def find(group):
        while parents[group] != group:
            group = parents[group]
        return group

    def union(first, second):
        a, b = sorted((find(first), find(second)))
        parents[b] = a

    by_digest = defaultdict(list)
    for record in records:
        by_digest[record.digest].append(record)
    unique, conflicts, duplicates = [], 0, 0
    for group in by_digest.values():
        for record in group[1:]:
            union(group[0].group, record.group)
        if len({record.label for record in group}) > 1:
            conflicts += len(group)
        else:
            unique.append(group[0])
            duplicates += len(group) - 1

    # Keep very similar frames together even if their recording names differ.
    for index, first in enumerate(unique):
        for second in unique[index + 1:]:
            if (first.perceptual_hash ^ second.perceptual_hash).bit_count() <= 4:
                union(first.group, second.group)
    return {group: find(group) for group in parents}, unique, conflicts, duplicates


def choose_splits(records: list[Image], groups: dict[str, str], seed: int) -> dict[str, str]:
    counts = defaultdict(Counter)
    totals = Counter(record.label for record in records)
    for record in records:
        counts[groups[record.group]][record.label] += 1
    names = sorted(counts)
    if len(names) < 6:
        raise ValueError("Too few independent image groups for a train/validation/test split.")
    holdout_count = max(1, round(len(names) * 0.15))
    rng = random.Random(seed)
    best, best_error = None, float("inf")
    for _ in range(1000):
        rng.shuffle(names)
        partitions = {"val": names[:holdout_count], "test": names[holdout_count:2 * holdout_count], "train": names[2 * holdout_count:]}
        error = 0.0
        for split, keys in partitions.items():
            for label, total in totals.items():
                fraction = sum(counts[key][label] for key in keys) / total
                target = 0.70 if split == "train" else 0.15
                error += (fraction - target) ** 2 + (10 if fraction == 0 else 0)
        if error < best_error:
            best_error = error
            best = {key: split for split, keys in partitions.items() for key in keys}
    return best


def prepare(root: Path, output: Path, seed: int = 307895) -> dict:
    if output.exists():
        raise FileExistsError(f"Choose a new output folder: {output}")
    records = scan_images(root)
    groups, unique, conflicts, duplicates = assign_groups(records)
    splits = choose_splits(unique, groups, seed)
    output.mkdir(parents=True)
    counts = defaultdict(Counter)
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["split", "label", "group", "source", "image", "sha256"])
        for record in unique:
            group = groups[record.group]
            split = splits[group]
            destination = output / split / record.label / f"{record.digest[:12]}_{record.path.name}"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(record.path, destination)
            counts[split][record.label] += 1
            writer.writerow([split, record.label, group, str(record.path), str(destination.relative_to(output)), record.digest])
    summary = {"input_images": len(records), "unique_images": len(unique), "conflicting_label_images_removed": conflicts,
               "duplicate_images_removed": duplicates, "groups": len(splits), "seed": seed,
               "splits": {split: dict(count) for split, count in counts.items()}, "group_splits": splits}
    (output / "preparation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=307895)
    args = parser.parse_args()
    print(json.dumps(prepare(args.dataset.resolve(), args.output.resolve(), args.seed), indent=2))
