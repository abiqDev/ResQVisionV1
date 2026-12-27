import argparse
import csv
import hashlib
import json
from pathlib import Path

import torch

from app.vision.learned import AccidentClassifier, predict_windows
from app.vision.learned_verification import IncidentVerifier, confirmation_features, predict_confirmation
from training.__main__ import load_clips
from training.verify import evaluate_method


def select_episode_policy(clips, candidates, confirmations, candidate_checkpoint):
    baseline, _ = evaluate_method(clips, candidates, confirmations, candidate_checkpoint)
    choices = []
    for candidate_threshold in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        for confirmation_threshold in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
            for cooldown in (4.0, 6.0, 8.0):
                for quiet in (3, 5):
                    policy = {"thresholds": (candidate_threshold, confirmation_threshold),
                              "cooldown_seconds": cooldown, "quiet_reset_steps": quiet}
                    metrics, _ = evaluate_method(clips, candidates, confirmations, candidate_checkpoint, **policy)
                    precision, recall = metrics["precision"] or 0.0, metrics["recall"] or 0.0
                    if recall == 0 or metrics["matched_alerts"] < baseline["matched_alerts"]:
                        continue
                    if metrics["unmatched_alerts"] >= baseline["unmatched_alerts"]:
                        continue
                    if metrics["false_positive_rate"] > baseline["false_positive_rate"]:
                        continue
                    f05 = 1.25 * precision * recall / (0.25 * precision + recall)
                    rank = (metrics["unmatched_alerts"] <= 0.65 * baseline["unmatched_alerts"],
                            f05, -metrics["unmatched_alerts"], recall, candidate_threshold, quiet)
                    choices.append((rank, policy))
    if not choices:
        raise RuntimeError("No episode policy reduced validation false alerts while retaining baseline recall.")
    return max(choices, key=lambda choice: choice[0])[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate sustained episode confirmation and compare frozen models.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, default=Path("models/accident-event-v1.pt"))
    parser.add_argument("--verifier", type=Path, default=Path("models/accident-verifier-v2.pt"))
    parser.add_argument("--weights", type=Path, default=Path("models/yolo11n.pt"))
    args = parser.parse_args()
    if args.checkpoint.exists() or (args.run_dir / "metrics.json").exists():
        parser.error("Choose a new checkpoint and report destination.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    candidate = torch.load(args.candidate, weights_only=True, map_location="cpu")
    verifier = torch.load(args.verifier, weights_only=True, map_location="cpu")
    with args.candidate.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != verifier["candidate_sha256"]:
            parser.error("The verifier requires its original candidate checkpoint.")
    with args.weights.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != candidate["detector_sha256"]:
            parser.error("Use the original detector weights.")

    detector = AccidentClassifier()
    detector.load_state_dict(candidate["model"])
    model = IncidentVerifier()
    model.load_state_dict(verifier["model"])
    clips = load_clips(args.manifest, args.weights, candidate["image_size"], args.cache_dir)
    parts = {name: [clip for clip in clips if clip.split == name] for name in ("validation", "test")}

    def predict(part):
        first = [predict_windows(detector, clip.windows, candidate["mean"], candidate["scale"]) for clip in part]
        second = [predict_confirmation(model, confirmation_features(clip.windows), verifier["mean"], verifier["scale"])
                  for clip in part]
        return first, second

    val_first, val_second = predict(parts["validation"])
    policy = select_episode_policy(parts["validation"], val_first, val_second, candidate)
    print(f"Frozen episode policy: {policy}", flush=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**verifier, **policy}, args.checkpoint)

    report = {"policy": policy, "partition_counts": {key: len(value) for key, value in parts.items()}}
    rows = []
    for split in ("validation", "test"):
        first, second = (val_first, val_second) if split == "validation" else predict(parts[split])
        report[split] = {}
        for name, options in (("previous", {}), ("v2", {"thresholds": verifier["thresholds"]}), ("episode", policy)):
            metrics, predictions = evaluate_method(parts[split], first, second, candidate, **options)
            report[split][name] = metrics
            rows.extend({"method": name, **row} for row in predictions)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.run_dir / "comparison.csv").open("x", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({key: report[key] for key in ("validation", "test")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
