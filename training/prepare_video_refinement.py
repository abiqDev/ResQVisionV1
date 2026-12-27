"""Prepare denser real-video supervision while keeping the original holdouts."""

import csv
import hashlib
import json
import math
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2


RUN = Path("data/video-refinement-v2")
MANIFEST = Path("data/focused-real-manifest.csv")
BASE = Path("data/incident-focus-corpus-v1")
REGIONS = Path("data/real-accident-regions-v1")
FRAMES = Path("data/focused-real-frames")
METADATA = Path.home() / "Downloads/dataset2/metadata-real.csv"


def link(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def read_frame(capture, index):
    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    if not ok or int(capture.get(cv2.CAP_PROP_POS_FRAMES)) != index + 1:
        return None
    return frame


def store_frame(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = frame.shape[:2]
    if max(height, width) > 1280:
        scale = 1280 / max(height, width)
        frame = cv2.resize(frame, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise OSError(f"Could not write {path}")


def prepare():
    report = RUN / "preparation.json"
    if report.is_file():
        print(report.read_text(encoding="utf-8"), flush=True)
        return
    with MANIFEST.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    with METADATA.open(encoding="utf-8-sig", newline="") as file:
        metadata = {Path(row["path"]).name: row for row in csv.DictReader(file)}
    groups = defaultdict(set)
    for row in rows:
        groups[row["source_group"]].add(row["split"])
    if any(len(splits) != 1 for splits in groups.values()):
        raise ValueError("A source group crosses the training and evaluation splits.")

    # Replay the previously deduplicated scene corpus and retain its validation/test.
    original_frames = {}
    with (BASE / "image-manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            source = BASE / row["image"]
            destination = RUN / "images" / row["split"] / row["label"] / source.name
            link(source, destination)
            if row["source"] == "video" and row["split"] == "train":
                original_frames[Path(row["original"]).stem] = destination

    existing = defaultdict(dict)
    for path in (REGIONS / "labels/train").glob("*.txt"):
        key, index = path.stem.rsplit("_", 1)
        existing[key][int(index)] = path
    scene = defaultdict(dict)
    for label in ("accident", "normal"):
        for path in (FRAMES / "accident-images/train" / label).glob("*.jpg"):
            key, index = path.stem.rsplit("_", 1)
            scene[key][int(index)] = (label, path)
    for split in ("val", "test"):
        for directory in ("images", "labels"):
            for path in (REGIONS / directory / split).iterdir():
                if path.is_file():
                    link(path, RUN / "regions" / directory / split / path.name)

    train = [row for row in rows if row["split"] == "train"]
    counts = Counter()
    failed = []
    for number, row in enumerate(train, 1):
        video = Path(row["path"])
        key = hashlib.sha256(str(video).encode()).hexdigest()[:24]
        marker = RUN / "processed" / f"{key}.json"
        if marker.is_file():
            result = json.loads(marker.read_text(encoding="utf-8"))
        else:
            result = Counter()
            capture = cv2.VideoCapture(str(video))
            try:
                count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = capture.get(cv2.CAP_PROP_FPS)
                if not capture.isOpened() or count <= 0 or not math.isfinite(fps) or fps <= 0:
                    raise ValueError("Unreadable video")
                if row["label"] == "weak_accident":
                    selection = {round((count - 1) * (0.05 + 0.9 * i / 7)) for i in range(8)}
                    for index in sorted(selection):
                        frame = read_frame(capture, index)
                        if frame is not None:
                            store_frame(frame, RUN / "weak/train" / key / f"{index:06d}.jpg")
                            result["weak_frames"] += 1
                    result["weak_clips"] += int(result["weak_frames"] > 0)
                else:
                    selection = {index: label for index, (label, _) in scene[key].items()}
                    if row["label"] == "normal":
                        selection.update({round((count - 1) * f): "normal" for f in (0.1, 0.3, 0.5, 0.7, 0.9)})
                    else:
                        contact = int(metadata[video.name]["accident_frame"])
                        selection[contact] = "accident"
                        for seconds in (5, 7):
                            index = contact - round(seconds * fps)
                            if index >= 0:
                                selection[index] = "normal"
                    for index, label in sorted(selection.items()):
                        stem = f"{key}_{index:06d}"
                        previous = original_frames.get(stem)
                        # Respect the earlier deduplication of the scene corpus.
                        scene_path = previous or RUN / "images/train" / label / f"video_{stem}.jpg"
                        frame = read_frame(capture, index)
                        if frame is None:
                            result["unreadable_frames"] += 1
                        else:
                            raw = RUN / "raw" / f"{stem}.jpg"
                            store_frame(frame, raw)
                            if previous is not None:
                                # Replacing a hard link would overwrite the old corpus.
                                temporary = scene_path.with_suffix(".tmp")
                                shutil.copyfile(raw, temporary)
                                temporary.replace(scene_path)
                            elif index not in scene[key]:
                                link(raw, scene_path)
                                result["additional_scene_frames"] += 1
                            result["raw_frames"] += 1
                        if index in existing[key] or label == "normal":
                            annotation = RUN / "regions/labels/train" / f"{stem}.txt"
                            destination = RUN / "regions/images/train" / f"{stem}.jpg"
                            if frame is not None:
                                link(raw, destination)
                            elif index in existing[key]:
                                link(REGIONS / "images/train" / f"{stem}.jpg", destination)
                            else:
                                continue
                            annotation.parent.mkdir(parents=True, exist_ok=True)
                            if index in existing[key]:
                                link(existing[key][index], annotation)
                            else:
                                annotation.write_text("", encoding="utf-8")
                                result["additional_region_negatives"] += 1
                            result[f"region_{label}"] += 1
            except (OSError, ValueError, KeyError) as error:
                failed.append({"video": str(video), "reason": str(error)})
                result["failed_clips"] += 1
            finally:
                capture.release()
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps(dict(result)), encoding="utf-8")
        counts.update(result)
        if number % 25 == 0 or number == len(train):
            print(f"Footage [{number}/{len(train)}] {dict(counts)}", flush=True)
    # Preserve every previous true training box even if original video decoding failed.
    for annotation in (REGIONS / "labels/train").glob("*.txt"):
        link(annotation, RUN / "regions/labels/train" / annotation.name)
        link(REGIONS / "images/train" / f"{annotation.stem}.jpg", RUN / "regions/images/train" / f"{annotation.stem}.jpg")
    config = {"path": (RUN / "regions").resolve().as_posix(), "train": "images/train", "val": "images/val",
              "test": "images/test", "names": ["accident"]}
    (RUN / "regions/dataset.yaml").write_text(json.dumps(config, indent=2), encoding="utf-8")
    result = {"training_recordings": len(train), "counts": dict(counts), "failures": failed,
              "scene_train_images": sum(1 for _ in (RUN / "images/train").rglob("*.jpg")),
              "region_train_images": sum(1 for _ in (RUN / "regions/images/train").glob("*.jpg"))}
    report.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    prepare()
