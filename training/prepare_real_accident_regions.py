"""Reuse timestamped Dataset2 scene frames with their real accident boxes."""

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path


def prepare(metadata: Path, manifest: Path, frames: Path, destination: Path):
    if (destination / "preparation.json").is_file():
        raise FileExistsError(f"Already prepared: {destination}")
    with metadata.open(encoding="utf-8-sig", newline="") as file:
        annotations = {Path(row["path"]).name: row for row in csv.DictReader(file)}
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    counts = Counter()
    failures = []
    normal_by_recording = defaultdict(list)
    for split in ("train", "val", "test"):
        for path in (frames / split / "normal").glob("*.jpg"):
            normal_by_recording[(split, path.stem.split("_", 1)[0])].append(path)

    def save(path, split, label, line):
        image = destination / "images" / split / path.name
        annotation = destination / "labels" / split / f"{path.stem}.txt"
        image.parent.mkdir(parents=True, exist_ok=True)
        annotation.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, image)
        annotation.write_text(line, encoding="utf-8")
        counts[(split, label)] += 1

    for row in rows:
        if row["label"] == "weak_accident":
            continue
        video = Path(row["path"])
        suffix = "val" if row["split"] == "validation" else row["split"]
        key = hashlib.sha256(str(video).encode()).hexdigest()[:24]
        for path in normal_by_recording[(suffix, key)]:
            save(path, suffix, "normal", "")
        if row["label"] != "accident":
            continue
        annotation = annotations.get(video.name)
        if annotation is None:
            failures.append({"video": str(video), "reason": "Missing real-region annotation"})
            continue
        frame_number = int(annotation["accident_frame"])
        path = frames / suffix / "accident" / f"{key}_{frame_number:06d}.jpg"
        if not path.is_file():
            failures.append({"video": str(video), "reason": "Exact annotated frame not available"})
            continue
        x1, y1, x2, y2 = (float(annotation[name]) for name in ("x1", "y1", "x2", "y2"))
        if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
            failures.append({"video": str(video), "reason": "Invalid region coordinates"})
            continue
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(1, x2), min(1, y2)
        if x1 >= x2 or y1 >= y2:
            failures.append({"video": str(video), "reason": "Degenerate region box"})
            continue
        line = f"0 {(x1+x2)/2:.8f} {(y1+y2)/2:.8f} {x2-x1:.8f} {y2-y1:.8f}\n"
        save(path, suffix, "accident", line)
    config = {"path": destination.resolve().as_posix(), "train": "images/train", "val": "images/val", "test": "images/test", "names": ["accident"]}
    (destination / "dataset.yaml").write_text(json.dumps(config, indent=2), encoding="utf-8")
    report = {"counts": {"/".join(key): value for key, value in sorted(counts.items())}, "failures": failures}
    (destination / "preparation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"counts": report["counts"], "skipped_accident_frames": len(failures)}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("data/focused-real-manifest.csv"))
    parser.add_argument("--frames", type=Path, default=Path("data/focused-real-frames/accident-images"))
    parser.add_argument("--output", type=Path, default=Path("data/real-accident-regions-v1"))
    args = parser.parse_args()
    prepare(args.metadata, args.manifest, args.frames, args.output)
