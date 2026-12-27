"""Save manually labelled vehicle crops from a recorded-video tracking result."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from app.vision.vehicle_types import VEHICLE_TYPES


def prepare(video: Path, review_result: Path, output: Path, specifications: list[str], samples_per_track: int = 8):
    data = json.loads(review_result.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    capture = cv2.VideoCapture(str(video))
    records = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or fps <= 0:
            raise ValueError("Could not read the correction recording.")
        for specification in specifications:
            identity, label, start, end = specification.split(":")
            identity, start, end = int(identity), float(start), float(end)
            if label not in VEHICLE_TYPES or start > end:
                raise ValueError(f"Invalid track correction: {specification}")
            matches = [(frame["time"], track) for frame in data["frames"] if start <= frame["time"] <= end
                       for track in frame["tracks"] if track["id"] == identity]
            if not matches:
                raise ValueError(f"No matching observations for track {identity}.")
            indices = np.unique(np.linspace(0, len(matches) - 1, min(samples_per_track, len(matches)), dtype=int))
            folder = output / "train" / label
            folder.mkdir(parents=True, exist_ok=True)
            for index in indices:
                seconds, track = matches[index]
                frame_number = round(seconds * fps)
                capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                ok, image = capture.read()
                if not ok:
                    continue
                height, width = image.shape[:2]
                x1, y1, x2, y2 = (round(value * scale) for value, scale in zip(track["box"], (width, height, width, height), strict=True))
                crop = image[y1:y2, x1:x2]
                if min(crop.shape[:2]) < 16:
                    continue
                destination = folder / f"{video.stem}_{identity}_{frame_number}.jpg"
                if cv2.imwrite(str(destination), crop):
                    records.append((label, identity, seconds, str(video), str(destination.relative_to(output))))
    finally:
        capture.release()
    with (output / "corrections.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["manual_label", "track_id", "seconds", "source_video", "crop"])
        writer.writerows(records)
    return len(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("review_result", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--track", action="append", required=True, help="track_id:label:start_seconds:end_seconds")
    args = parser.parse_args()
    print(f"Saved {prepare(args.video, args.review_result, args.output, args.track)} manually labelled crops.")
