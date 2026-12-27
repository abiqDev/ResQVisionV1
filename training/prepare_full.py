"""Build a grouped temporal training manifest from the complete video datasets."""

import argparse
import csv
import hashlib
import math
from collections import Counter
from pathlib import Path

from training.prepare import group_for
from training.prepare_synthetic_detector import partition


def split_for(group: str, *, training_only=False) -> str:
    index = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
    if training_only:
        return "train" if index < 80 else "validation"
    return "train" if index < 75 else "validation" if index < 90 else "test"


def prepare(dataset1: Path, dataset2: Path, output: Path):
    rows = []
    fields = ("path", "label", "accident_seconds", "split", "source_group", "category")
    with (dataset2 / "metadata-real.csv").open(encoding="utf-8-sig", newline="") as file:
        real = list(csv.DictReader(file))
    test_groups = {group_for(Path(row["path"])) for row in real if row["split_in_distribution"] == "test"}
    for row in real:
        path = dataset2 / row["path"]
        group = group_for(path)
        split = "test" if group in test_groups else split_for(f"real:{group}", training_only=True)
        rows.append((str(path.resolve()), "accident", row["accident_time"], split, f"real:{group}", row["type"]))
    with (dataset2 / "metadata-synthetic.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            path = dataset2 / row["rgb_path"]
            split = partition(row)
            group = f"synthetic:{row['map']}:{row['camera_position']}"
            rows.append((str(path.resolve()), "accident", row["accident_time"], "validation" if split == "val" else split, group, row["type"]))
    # Exact duplicate recordings in dataset1 share a split. The filenames do not
    # identify the original cameras, so source grouping beyond hashes is unavailable.
    seen = set()
    for path in sorted(dataset1.glob("*/*.mp4")):
        with path.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        group = f"dataset1:{digest}"
        label = "normal" if path.parent.name == "negative_samples" else "weak_accident"
        identity = (digest, label)
        if identity in seen:
            continue
        seen.add(identity)
        rows.append((str(path.resolve()), label, "", split_for(group), group, path.parent.name))
    if any(not Path(row[0]).is_file() or (row[1] == "accident" and not math.isfinite(float(row[2]))) for row in rows):
        raise ValueError("The manifest contains missing footage or invalid timestamps.")
    # Conflicting exact duplicate labels cannot be safely supervised.
    conflicts = {digest for digest, label in seen if label == "normal" and (digest, "weak_accident") in seen}
    rows = [row for row in rows if row[4].removeprefix("dataset1:") not in conflicts]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)
    print(f"Manifest: {len(rows)} recordings; {len(conflicts)} conflicting duplicate groups excluded", flush=True)
    print(dict(Counter((row[3], row[1]) for row in rows)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset1", type=Path)
    parser.add_argument("dataset2", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.dataset1, args.dataset2, args.output)
