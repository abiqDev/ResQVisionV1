"""Prepare a road-user detection dataset from the annotated synthetic videos."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2


CLASS_TAGS = {12: "person", 14: "car", 15: "truck", 16: "bus", 18: "motorcycle", 19: "bicycle", 29: "van"}
TAG_INDEX = {tag: index for index, tag in enumerate(CLASS_TAGS)}


def annotation_path(root: Path, source: str) -> Path:
    path = root / source
    candidates = (path, path.with_suffix(""), path.with_suffix("") / path.with_suffix("").name)
    return next(candidate for candidate in candidates if candidate.is_file())


def partition(row: dict) -> str:
    # Keep the same simulated camera in one partition across accident/weather variants.
    key = f"{row['map']}:{row['camera_position']}"
    value = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100
    return "train" if value < 75 else "val" if value < 90 else "test"


def prepare(root: Path, destination: Path, frames_per_clip: int = 2) -> None:
    destination = destination.resolve()
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            (destination / kind / split).mkdir(parents=True, exist_ok=True)
    with (root / "metadata-synthetic.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    counts = Counter()
    failures = []
    for index, row in enumerate(rows, 1):
        video = root / row["rgb_path"]
        split = partition(row)
        try:
            source = annotation_path(root, row["annotations_path"])
            opener = gzip.open if source.suffix == ".gz" else open
            with opener(source, "rt", encoding="utf-8") as file:
                annotations = {item["iteration"]: item["objects"] for item in json.load(file)["base"]}
            offset = int(row["annotations_start_offset"])
            count = int(row["no_frames"])
            accident = min(count - 1, int(row["accident_frame"]))
            selections = sorted(set([accident] + [round(accident * i / frames_per_clip) for i in range(frames_per_clip - 1)]))
            capture = cv2.VideoCapture(str(video))
            try:
                for frame_number in selections:
                    stem = f"{video.stem}_{frame_number:06d}"
                    image = destination / "images" / split / f"{stem}.jpg"
                    label = destination / "labels" / split / f"{stem}.txt"
                    if image.is_file() and label.is_file():
                        counts[split] += 1
                        continue
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                    ok, frame = capture.read()
                    if not ok:
                        raise ValueError(f"Could not decode frame {frame_number}")
                    height, width = frame.shape[:2]
                    boxes = []
                    for obj in annotations[offset + frame_number]:
                        if obj.get("tag") not in TAG_INDEX or not obj.get("2d_bbox"):
                            continue
                        (x1, y1), (x2, y2) = obj["2d_bbox"]
                        x1, x2 = max(0, x1), min(width, x2)
                        y1, y2 = max(0, y1), min(height, y2)
                        if x2 <= x1 or y2 <= y1:
                            continue
                        box = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height), (x2 - x1) / width, (y2 - y1) / height)
                        boxes.append(f"{TAG_INDEX[obj['tag']]} " + " ".join(f"{value:.7f}" for value in box))
                    if not cv2.imwrite(str(image), frame, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                        raise ValueError(f"Could not save {image}")
                    label.write_text("\n".join(boxes) + "\n", encoding="utf-8")
                    counts[split] += 1
            finally:
                capture.release()
        except (OSError, ValueError, KeyError, StopIteration) as error:
            failures.append({"video": str(video), "error": str(error)})
        if index % 100 == 0 or index == len(rows):
            print(f"Prepared {index}/{len(rows)} recordings: {dict(counts)}; failures: {len(failures)}", flush=True)
    config = {"path": destination.as_posix(), "train": "images/train", "val": "images/val", "test": "images/test", "names": list(CLASS_TAGS.values())}
    # JSON is valid YAML and avoids an additional parsing dependency here.
    (destination / "dataset.yaml").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (destination / "preparation.json").write_text(json.dumps({"recordings": len(rows), "images": dict(counts), "failures": failures}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--frames-per-clip", type=int, default=2)
    args = parser.parse_args()
    if args.frames_per_clip < 1:
        parser.error("Use at least one frame per clip.")
    prepare(args.root, args.destination, args.frames_per_clip)
