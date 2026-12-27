import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

from app.vision.video import YoloByteTracker, analyze_video
from evaluation.metrics import ClipScore, score_clip, summarize


@dataclass(frozen=True)
class Clip:
    path: Path
    accident_seconds: float | None


def read_manifest(path: Path) -> list[Clip]:
    clips = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source)
        if not {"path", "label", "accident_seconds"} <= set(rows.fieldnames or []):
            raise ValueError("The manifest needs path, label, and accident_seconds columns.")

        for row in rows:
            video_path = (row.get("path") or "").strip()
            label = (row.get("label") or "").strip()
            timestamp = (row.get("accident_seconds") or "").strip()
            if not video_path or label not in {"accident", "normal"}:
                raise ValueError(f"Invalid path or label on manifest line {rows.line_num}.")

            seconds = None
            if label == "accident":
                try:
                    seconds = float(timestamp)
                except ValueError:
                    raise ValueError(f"Accident timestamp required on manifest line {rows.line_num}.") from None
                if not isfinite(seconds) or seconds < 0:
                    raise ValueError(f"Invalid accident timestamp on manifest line {rows.line_num}.")
            elif timestamp:
                raise ValueError(f"Leave the timestamp blank for normal footage on line {rows.line_num}.")

            video = (path.parent / video_path).resolve()
            if video in seen or not video.is_file():
                raise ValueError(f"Duplicate or missing video on manifest line {rows.line_num}: {video}")
            seen.add(video)
            clips.append(Clip(video, seconds))

    if not clips:
        raise ValueError("The manifest contains no clips.")
    return clips


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate accident alerts against labelled clips.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("models/yolo11n.pt"))
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--match-window", type=float, default=1.0, help="Allowed contact offset in seconds")
    args = parser.parse_args()
    if not args.weights.is_file() or args.weights.suffix.lower() != ".pt":
        parser.error("supply a local YOLO .pt file with --weights")
    if not isfinite(args.match_window) or args.match_window <= 0:
        parser.error("--match-window must be a positive number of seconds")
    if args.image_size <= 0:
        parser.error("--image-size must be positive")
    try:
        clips = read_manifest(args.manifest)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        output_file = args.output.open("x", encoding="utf-8-sig", newline="")
    except (OSError, ValueError) as error:
        parser.error(str(error))

    scores: list[ClipScore] = []
    fields = (
        "path", "accident_seconds", "frames", "tracked_frames", "candidates", "verified_events",
        "candidate_times", "alert_contact_times", "labelled_accident", "candidate_near_label",
        "matched_alert", "unmatched_alerts", "verification_delay_seconds", "error",
    )
    with output_file:
        writer = csv.DictWriter(output_file, fields)
        writer.writeheader()
        for number, clip in enumerate(clips, 1):
            row = {"path": str(clip.path), "accident_seconds": clip.accident_seconds}
            events = []
            candidates = []
            try:
                tracker = YoloByteTracker(args.weights, device=args.device, image_size=args.image_size)
                video = analyze_video(clip.path, tracker, events.append, on_candidate=candidates.append)
            except ModuleNotFoundError as error:
                raise SystemExit(f"Missing dependency {error.name}. Install requirements-vision.txt.") from None
            except (OSError, RuntimeError, ValueError) as error:
                row["error"] = str(error)
            else:
                score = score_clip(clip.accident_seconds, candidates, events, args.match_window)
                scores.append(score)
                row.update(asdict(video))
                row.update(asdict(score))
                row["candidate_times"] = json.dumps(candidates)
                row["alert_contact_times"] = json.dumps([event.contact_time for event in events])
            writer.writerow(row)
            output_file.flush()
            print(f"[{number}/{len(clips)}] {clip.path.name}", file=sys.stderr, flush=True)

    print(json.dumps({
        "match_window_seconds": args.match_window,
        "clips_with_errors": len(clips) - len(scores),
        **summarize(scores),
    }, indent=2))
    return int(len(scores) != len(clips))


if __name__ == "__main__":
    raise SystemExit(main())
