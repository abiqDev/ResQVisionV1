"""Convert previously captured nominal-frame track caches to presentation timestamps."""

import argparse
import json
from pathlib import Path

import cv2

from app.vision.frame_clock import FrameClock


def retime(source: Path, destination: Path) -> None:
    rows = json.loads((source / "selection.json").read_text(encoding="utf-8"))
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "selection.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for index, row in enumerate(rows, 1):
        data = json.loads((source / f"{index:02d}.json").read_text(encoding="utf-8"))
        capture = cv2.VideoCapture(row["path"])
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not capture.isOpened() or fps <= 0:
                raise ValueError(f"Cannot decode timestamps for {row['path']}")
            clock = FrameClock(fps)
            timestamps = []
            while True:
                ok, _ = capture.read()
                if not ok:
                    break
                timestamps.append(clock.time(capture.get(cv2.CAP_PROP_POS_MSEC)))
        finally:
            capture.release()
        for frame in data["frames"]:
            source_frame = frame.get("source_frame", round(frame["time"] * fps))
            frame["source_frame"] = source_frame
            frame["time"] = round(timestamps[source_frame], 4)
        data["time_basis"] = "presentation_timestamp"
        (destination / f"{index:02d}.json").write_text(json.dumps(data), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    retime(args.source, args.destination)
