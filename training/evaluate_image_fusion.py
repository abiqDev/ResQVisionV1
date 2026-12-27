"""Evaluate whether visual image evidence can filter existing v4 video incidents."""

import argparse
import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from app.vision.image_evidence import ImageEvidenceClassifier, event_image_score, video_image_scores
from app.vision.learned import LearnedEvent
from evaluation.metrics import score_clip, summarize


@dataclass
class VideoEvidence:
    path: Path
    split: str
    accident: float | None
    candidate_near_label: bool
    events: list[LearnedEvent]
    image_scores: list[float | None]


def evaluate(clips: list[VideoEvidence], threshold: float | None) -> dict:
    results = []
    for clip in clips:
        events = [event for event, score in zip(clip.events, clip.image_scores, strict=True)
                  if threshold is None or score is None or score >= threshold]
        candidate_times = [clip.accident] if clip.accident is not None and clip.candidate_near_label else []
        results.append(score_clip(clip.accident, candidate_times, events, 1.0))
    return summarize(results)


def choose_threshold(clips: list[VideoEvidence]) -> float | None:
    baseline = evaluate(clips, None)
    choices = []
    for threshold in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        result = evaluate(clips, threshold)
        if (result["matched_alerts"] >= baseline["matched_alerts"]
                and result["unmatched_alerts"] < baseline["unmatched_alerts"]
                and result["false_positive_rate"] <= baseline["false_positive_rate"]):
            choices.append((result["unmatched_alerts"], result["false_positive_rate"], threshold))
    return min(choices)[-1] if choices else None


def run(weights: Path, video_report: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Choose a new evaluation directory: {output}")
    torch.set_num_threads(4)
    classifier = ImageEvidenceClassifier(weights)
    with video_report.open(encoding="utf-8-sig", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["method"] == "episode"]
    clips = []
    for index, row in enumerate(rows, 1):
        events = [LearnedEvent(**event) for event in json.loads(row["alerts"])]
        video = Path(row["path"])
        ranges = [(max(0, event.contact_time - 0.4), event.verification_time) for event in events]
        scores = video_image_scores(video, classifier, ranges) if ranges else []
        evidence = [event_image_score(scores, event.contact_time, event.verification_time) for event in events]
        clips.append(VideoEvidence(video, row["split"], float(row["accident_seconds"]) if row["accident_seconds"] else None,
                                   row["candidate_near_label"] == "True", events, evidence))
        print(f"[{index}/{len(rows)}] {row['split']} {video.name}: {len(events)} events", flush=True)
    validation = [clip for clip in clips if clip.split == "validation"]
    test = [clip for clip in clips if clip.split == "test"]
    threshold = choose_threshold(validation)
    report = {"image_model": str(weights), "baseline_video_report": str(video_report), "threshold": threshold,
              "validation": {"v4": evaluate(validation, None), "with_image_evidence": evaluate(validation, threshold)},
              "test": {"v4": evaluate(test, None), "with_image_evidence": evaluate(test, threshold)}}
    output.mkdir(parents=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output / "video_evidence.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["video", "split", "accident_seconds", "event", "image_score"])
        for clip in clips:
            for event, score in zip(clip.events, clip.image_scores, strict=True):
                writer.writerow([str(clip.path), clip.split, clip.accident, json.dumps(asdict(event)), score])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("models/accident-image-v1.pt"))
    parser.add_argument("--video-report", type=Path, default=Path("data/verification-v4/comparison.csv"))
    parser.add_argument("--output", type=Path, default=Path("data/image-fusion-v1"))
    args = parser.parse_args()
    print(json.dumps(run(args.weights, args.video_report, args.output), indent=2))
