import argparse
import csv
import hashlib
import random
import re
from collections import Counter
from pathlib import Path

import cv2


def group_for(path: Path) -> str:
    # Keep numbered local videos and source-ID-based clips in their own groups.
    numbered = re.match(r"^(video\d+)_", path.stem, re.IGNORECASE)
    if numbered:
        return numbered.group(1).lower()
    return path.stem[:11]


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a small grouped real-video training baseline.")
    parser.add_argument("dataset1", type=Path)
    parser.add_argument("dataset2", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2729)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    args = parser.parse_args()
    rng = random.Random(args.seed)
    excluded = set()
    excluded_groups = set()
    digests = set()
    for exclusion in args.exclude:
        with exclusion.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                path = Path(row["path"]).resolve()
                excluded.add(path)
                if path.parent.name == "real_videos":
                    excluded_groups.add(group_for(path))
                if path.parent.name == "negative_samples" and path.is_file():
                    with path.open("rb") as video_file:
                        digests.add(hashlib.file_digest(video_file, "sha256").hexdigest())

    with (args.dataset2 / "metadata-real.csv").open(encoding="utf-8-sig", newline="") as file:
        metadata = list(csv.DictReader(file))
    rng.shuffle(metadata)
    rows = []
    groups = set(excluded_groups)
    for partition, source, quotas in (
        ("train", "train", {"head-on": 4, "rear-end": 8, "t-bone": 12, "sideswipe": 4, "single": 4}),
        ("validation", "train", {"head-on": 1, "rear-end": 3, "t-bone": 4, "sideswipe": 2, "single": 2}),
        ("test", "test", {"head-on": 2, "rear-end": 3, "t-bone": 3, "sideswipe": 2, "single": 2}),
    ):
        counts = Counter()
        for row in metadata:
            category = row["type"]
            if category not in quotas or counts[category] >= quotas[category]:
                continue
            if row["split_in_distribution"] != source or row["split_geo_aware"] != source:
                continue
            path = (args.dataset2 / row["path"]).resolve()
            group = group_for(path)
            if path in excluded or group in groups or not path.is_file():
                continue
            try:
                frames, duration, accident = int(row["no_frames"]), float(row["duration"]), float(row["accident_time"])
            except (ValueError, TypeError):
                continue
            if not (0 < frames <= 300 and 2.0 <= accident <= duration - 1):
                continue
            rows.append((str(path), "accident", accident, partition, group, category))
            groups.add(group)
            counts[category] += 1
        if not counts:
            raise RuntimeError(f"No eligible accident videos for {partition}")
        print(partition, dict(counts))

    negatives = sorted((args.dataset1 / "negative_samples").glob("*.mp4"))
    rng.shuffle(negatives)
    for partition in ("train", "validation", "test"):
        needed = sum(row[3] == partition and row[1] == "accident" for row in rows)
        selected = 0
        for path in negatives:
            path = path.resolve()
            if path in excluded:
                continue
            cap = cv2.VideoCapture(str(path))
            try:
                fps = cap.get(cv2.CAP_PROP_FPS)
                frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            finally:
                cap.release()
            if not (fps >= 5 and fps * 2 <= frames <= 300):
                continue
            with path.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
            if digest in digests:
                continue
            digests.add(digest)
            excluded.add(path)
            rows.append((str(path), "normal", "", partition, digest, "normal"))
            selected += 1
            if selected == needed:
                break
        if selected != needed:
            raise RuntimeError(f"Insufficient normal clips for {partition}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("path", "label", "accident_seconds", "split", "source_group", "category"))
        writer.writerows(rows)
    print(dict(Counter((row[3], row[1]) for row in rows)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
