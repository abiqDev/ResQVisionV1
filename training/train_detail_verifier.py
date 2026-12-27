"""Train the temporal verifier on recorded high-resolution track measurements."""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import torch

from app.review.tracking import TRACKING_IMAGE_SIZE
from app.vision.detail_prediction import detailed_windows
from app.vision.learned import LearnedEvent, predict_windows
from app.vision.learned_verification import confirmation_features, predict_confirmation
from evaluation.metrics import score_clip, summarize
from training.__main__ import Clip, calibrate, fit
from training.verify import evaluate_method, fit_verifier


def load_detail_clips(folder: Path) -> list[Clip]:
    rows = json.loads((folder / "selection.json").read_text(encoding="utf-8"))
    clips = []
    for index, row in enumerate(rows, 1):
        path = Path(row["path"])
        tracking = json.loads((folder / f"{index:02d}.json").read_text(encoding="utf-8"))
        if tracking.get("time_basis") != "presentation_timestamp":
            raise ValueError("Prepare detailed training tracks using decoded frame presentation timestamps.")
        times, windows = detailed_windows(path, tracking)
        accident = float(row["accident_seconds"]) if row["label"] == "accident" else None
        clips.append(Clip(path, row["split"], accident, times, windows))
    return clips


def old_metrics(clips, baseline):
    scores = []
    for clip in clips:
        row = baseline[str(clip.path)]
        candidate_times = [clip.accident] if clip.accident is not None and row["candidate_near_label"] == "True" else []
        scores.append(score_clip(clip.accident, candidate_times, [LearnedEvent(**event) for event in json.loads(row["alerts"])], 1.0))
    return summarize(scores)


def choose_policy(clips, first, second, candidate, baseline):
    choices = []
    for a, b, cooldown, quiet in itertools.product((0.30, 0.40, 0.50, 0.60, 0.70, 0.80),
                                                  (0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85), (4.0, 8.0), (3, 5)):
        policy = {"thresholds": (a, b), "cooldown_seconds": cooldown, "quiet_reset_steps": quiet}
        result, _ = evaluate_method(clips, first, second, candidate, **policy)
        precision, recall = result["precision"] or 0.0, result["recall"] or 0.0
        f05 = 1.25 * precision * recall / (0.25 * precision + recall) if precision + recall else 0.0
        rank = (result["false_positive_rate"] <= baseline["false_positive_rate"], result["matched_alerts"] > 0,
                f05, -result["unmatched_alerts"], result["matched_alerts"], a, b)
        choices.append((rank, policy))
    return max(choices, key=lambda item: item[0])[1]


def train(train_cache: Path, holdout_cache: Path, weights: Path, candidate_path: Path, verifier_path: Path, output: Path, device: str = "cpu"):
    if candidate_path.exists() or verifier_path.exists() or output.exists():
        raise FileExistsError("Choose new model and report destinations.")
    torch.set_num_threads(4)
    training = load_detail_clips(train_cache)
    holdout = load_detail_clips(holdout_cache)
    parts = {split: [clip for clip in holdout if clip.split == split] for split in ("validation", "test")}
    with Path("data/verification-v4/comparison.csv").open(encoding="utf-8-sig", newline="") as file:
        baseline = {row["path"]: row for row in csv.DictReader(file) if row["method"] == "episode"}
    model, mean, scale, _ = fit(training, 40, 2729, device)
    candidate_scores = [predict_windows(model, clip.windows, mean, scale) for clip in training]
    verifier, verifier_mean, verifier_scale, _ = fit_verifier(training, candidate_scores, 40, 7491, device)
    val_first = [predict_windows(model, clip.windows, mean, scale) for clip in parts["validation"]]
    threshold, consecutive = calibrate(parts["validation"], val_first)
    with weights.open("rb") as file:
        candidate = {"model": model.state_dict(), "mean": mean, "scale": scale, "threshold": threshold,
                     "consecutive": consecutive, "tracking_image_size": TRACKING_IMAGE_SIZE,
                     "time_basis": "presentation_timestamp",
                     "detector_sha256": hashlib.file_digest(file, "sha256").hexdigest()}
    val_second = [predict_confirmation(verifier, confirmation_features(clip.windows), verifier_mean, verifier_scale) for clip in parts["validation"]]
    policy = choose_policy(parts["validation"], val_first, val_second, candidate, old_metrics(parts["validation"], baseline))
    candidate_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(candidate, candidate_path)
    with candidate_path.open("rb") as file:
        verification = {"model": verifier.state_dict(), "mean": verifier_mean, "scale": verifier_scale,
                        "candidate_sha256": hashlib.file_digest(file, "sha256").hexdigest(), **policy}
    torch.save(verification, verifier_path)
    report = {"device": device, "training_clips": len(training), "training_includes_user_recording": True, "validation_policy": policy, "splits": {}}
    rows = []
    for split, clips in parts.items():
        first = [predict_windows(model, clip.windows, mean, scale) for clip in clips]
        second = [predict_confirmation(verifier, confirmation_features(clip.windows), verifier_mean, verifier_scale) for clip in clips]
        result, predictions = evaluate_method(clips, first, second, candidate, **policy)
        report["splits"][split] = {"v4": old_metrics(clips, baseline), "detail": result}
        rows.extend(predictions)
    target = next(clip for clip in training if clip.path.stem == "ygTLvXB2H_o_01")
    _, detail = evaluate_method([target], [predict_windows(model, target.windows, mean, scale)],
                                [predict_confirmation(verifier, confirmation_features(target.windows), verifier_mean, verifier_scale)], candidate, **policy)
    report["training_clip_check"] = detail[0]
    output.mkdir(parents=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_cache", type=Path)
    parser.add_argument("holdout_cache", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("models/yolo11n.pt"))
    parser.add_argument("--candidate", type=Path, default=Path("models/accident-detail-event-v1.pt"))
    parser.add_argument("--verifier", type=Path, default=Path("models/accident-detail-verifier-v1.pt"))
    parser.add_argument("--output", type=Path, default=Path("data/detail-verification-v1"))
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cuda:0 or cpu")
    args = parser.parse_args()
    print(json.dumps(train(args.train_cache, args.holdout_cache, args.weights, args.candidate, args.verifier, args.output, args.device), indent=2))
