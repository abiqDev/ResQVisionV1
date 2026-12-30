"""Recover manually drawn accident regions and pair them with clean source images."""

import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from training.dataset4_joint_refinement import write_labels
from training.prepare_incident_focus import image_id


RUN = Path("data/latest-manual-regions-v1")
PREVIOUS = Path("data/incident-focus-corpus-v1")
REAL = Path("data/real-accident-regions-v1")
DATASET4 = Path.home() / "Downloads/dataset4/data"
DATASET3 = Path.home() / "Downloads/dataset3/data"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def perceptual_hash(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    coefficients = cv2.dct(cv2.resize(gray, (32, 32)).astype(np.float32))[:8, :8].flatten()[1:]
    return int.from_bytes(np.packbits(coefficients > np.median(coefficients)).tobytes(), "big")


def align_canvas(marked, clean):
    height, width = clean.shape[:2]
    extra_height, extra_width = marked.shape[0] - height, marked.shape[1] - width
    if not 0 <= extra_width <= 16 or not 0 <= extra_height <= 16:
        raise ValueError("The edited image has a different geometry from the clean copy.")
    # Paint can expand its canvas when a rectangle crosses the image edge.
    candidates = [(float(cv2.absdiff(marked[y:y+height, x:x+width], clean).mean()), x, y)
                  for y in range(extra_height+1) for x in range(extra_width+1)]
    _, x, y = min(candidates)
    return marked[y:y+height, x:x+width], (x, y)


def extract_boxes(marked, clean, reviewed_freehand=False):
    marked, offset = align_canvas(marked, clean)
    edited, original = marked.astype(np.int16), clean.astype(np.int16)
    delta = np.max(np.abs(edited - original), axis=2)
    red = (edited[:, :, 2] >= 150) & (edited[:, :, 2] - edited[:, :, 1] >= 55) & (edited[:, :, 2] - edited[:, :, 0] >= 55)
    mask = (red & (delta >= 25)).astype(np.uint8)
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = clean.shape[:2]
    band = max(4, round(min(height, width) * 0.008))
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if min(w, h) < 12:
            continue
        tile = closed[y:y+h, x:x+w]
        edges = [tile[:band].max(0).mean(), tile[-band:].max(0).mean(), tile[:, :band].max(1).mean(), tile[:, -band:].max(1).mean()]
        # A rectangle clipped by the original image boundary can lack one edge.
        required = [coverage for coverage, at_boundary in zip(edges, (y <= 1, y+h >= height-1, x <= 1, x+w >= width-1), strict=True) if not at_boundary]
        if required and min(required) >= 0.65:
            boxes.append((x, y, x+w, y+h))
    if not boxes and reviewed_freehand and contours:
        # The user drew a closed freehand outline on test_30.jpg. Its enclosing
        # rectangle is the corresponding YOLO bounding box.
        x, y, w, h = max((cv2.boundingRect(contour) for contour in contours), key=lambda box: box[2]*box[3])
        if min(w, h) >= 12:
            boxes.append((x, y, x+w, y+h))
    outside = cv2.dilate(mask, np.ones((15, 15), np.uint8)) == 0
    error = float(np.abs(edited - original)[outside].mean())
    if not boxes or not np.isfinite(error) or error > 8:
        raise ValueError(f"Unable to recover a reliable boundary box on the clean image (background MAE {error:.2f}).")
    return boxes, offset, error


def recover_annotations(include_training_folders=False):
    clean4 = PREVIOUS / "regions/images"
    clean3 = PREVIOUS / "dataset3-clean"
    clean4_index = {path.stem: path for path in clean4.glob("*/*.jpg")}
    source_rows = {Path(row["source"]): row for row in rows(clean3 / "manifest.csv")}
    snapshot_time = (PREVIOUS / "preparation.json").stat().st_mtime
    folders = [("dataset4", DATASET4 / "valid/images"), ("dataset3", DATASET3 / "val/Accident")]
    if include_training_folders:
        folders.extend((("dataset4", DATASET4 / "train/images"), ("dataset3", DATASET3 / "train/Accident")))
    recovered, unresolved = [], []
    for source, folder in folders:
        for path in sorted(folder.glob("*.jpg")):
            if source == "dataset4":
                key = hashlib.sha256(str(path).encode()).hexdigest()[:24]
                clean = clean4_index.get(key)
                split = clean.parent.name if clean else None
                group = str(image_id(path) // 50)
            else:
                row = source_rows.get(path)
                clean = clean3 / row["image"] if row else None
                split = row["split"] if row else None
                group = row["group"] if row else None
            if clean is None or not clean.is_file():
                if path.stat().st_mtime > snapshot_time:
                    unresolved.append({"path": str(path), "reason": "Clean original unavailable for a recently modified image"})
                continue
            checksum = digest(clean)
            if digest(path) == checksum:
                continue
            marked, original = cv2.imread(str(path)), cv2.imread(str(clean))
            if marked is None or original is None:
                unresolved.append({"path": str(path), "reason": "Unreadable image"})
                continue
            freehand = source == "dataset3" and path.name == "test_30.jpg"
            try:
                boxes, offset, error = extract_boxes(marked, original, freehand)
            except ValueError as exc:
                unresolved.append({"path": str(path), "reason": str(exc)})
                continue
            height, width = original.shape[:2]
            normalized = [((x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height) for x1,y1,x2,y2 in boxes]
            recovered.append({"source": source, "marked": str(path), "clean": str(clean), "split": split, "group": group,
                              "sha256": checksum, "marked_sha256": digest(path), "boxes": boxes, "normalized_boxes": normalized,
                              "canvas_offset": offset, "background_mae": error, "reviewed_freehand": freehand})
    return recovered, unresolved


def quarantine_holdout_duplicates(records):
    heldout_digests = {row["sha256"] for row in rows(PREVIOUS / "image-manifest.csv") if row["split"] != "train"}
    real_holdouts = []
    for split in ("val", "test"):
        for path in (REAL / "images" / split).glob("*.jpg"):
            heldout_digests.add(digest(path))
            frame = cv2.imread(str(path))
            if frame is not None:
                real_holdouts.append((perceptual_hash(frame), path))
    for item in records:
        if item["split"] != "train":
            continue
        image_hash = perceptual_hash(cv2.imread(item["clean"]))
        match = next((path for value, path in real_holdouts if (image_hash ^ value).bit_count() <= 4), None)
        if item["sha256"] in heldout_digests or match is not None:
            item["split"] = "reserved"
            item["reserved_reason"] = f"Possible held-out duplicate: {match}" if match is not None else "Exact held-out duplicate"


def prepare(destination=RUN / "manual", include_training_folders=False):
    metadata = destination / "annotations.json"
    if metadata.is_file():
        return json.loads(metadata.read_text(encoding="utf-8"))
    records, unresolved = recover_annotations(include_training_folders)
    if not records:
        raise ValueError("No user-drawn accident-region annotations were recovered.")
    quarantine_holdout_duplicates(records)
    counts = Counter()
    for item in records:
        key = hashlib.sha256(item["marked"].encode()).hexdigest()[:24]
        image = destination / "images" / item["split"] / f"{item['source']}_{key}.jpg"
        image.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item["clean"], image)
        write_labels(destination / "labels" / item["split"] / (image.stem + ".txt"), item["normalized_boxes"])
        item["image"] = str(image)
        counts[f"{item['source']}/{item['split']}"] += 1
    config = {"path": destination.resolve().as_posix(), "train": "images/train", "val": "images/val", "test": "images/test", "names": ["accident"]}
    (destination / "dataset.yaml").write_text(json.dumps(config, indent=2), encoding="utf-8")
    result = {"counts": dict(counts), "annotations": records, "unresolved": unresolved}
    metadata.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"counts": result["counts"], "recovered_images": len(records), "boxes": sum(len(item["boxes"]) for item in records), "unresolved": unresolved}, indent=2), flush=True)
    return result


if __name__ == "__main__":
    prepare()
