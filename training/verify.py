import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from app.vision.learned import AccidentClassifier, predict_windows, verify_scores
from app.vision.learned_verification import (
    IncidentVerifier, confirmation_features, confirm_events, predict_confirmation,
)
from evaluation.metrics import score_clip, summarize
from training.__main__ import load_clips


def verification_examples(clips, candidate_scores):
    inputs, labels, weights = [], [], []
    for clip, scores in zip(clips, candidate_scores, strict=True):
        if clip.split != "train" or clip.weak_accident:
            continue
        features = confirmation_features(clip.windows)
        times = clip.times[:len(features)]
        if clip.accident is None:
            positive = np.zeros(len(times), dtype=bool)
            negative = np.ones(len(times), dtype=bool)
        else:
            offset = np.abs(times - clip.accident)
            positive = offset <= 0.65
            negative = offset >= 1.4
        use = positive | negative
        hard_negatives = negative & (scores[:len(features)] >= 0.5)
        inputs.append(features[use])
        labels.append(positive[use].astype(np.float32))
        weights.append(np.where(hard_negatives[use], 2.0, 1.0))
    return (torch.as_tensor(np.concatenate(inputs), dtype=torch.float32),
            torch.as_tensor(np.concatenate(labels), dtype=torch.float32),
            torch.as_tensor(np.concatenate(weights), dtype=torch.float32))


def fit_verifier(clips, candidate_scores, epochs, seed, device="cpu"):
    torch.manual_seed(seed)
    x, labels, weights = verification_examples(clips, candidate_scores)
    x, labels, weights = x.to(device), labels.to(device), weights.to(device)
    if not 0 < labels.sum() < len(labels):
        raise ValueError("Verification training requires accident and negative examples.")
    mean, scale = x.mean(dim=0), x.std(dim=0).clamp_min(1e-3)
    x = (x - mean) / scale
    model = IncidentVerifier().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    positive_weight = weights[labels == 0].sum() / labels.sum()
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weight, reduction="none")
    print(f"Verification training: {len(labels)} contexts; {int(labels.sum())} accident contexts; "
          f"{int((weights > 1).sum())} hard negatives", flush=True)
    history = []
    weak_contexts = []
    for clip, scores in zip(clips, candidate_scores, strict=True):
        if clip.split == "train" and clip.weak_accident:
            features = confirmation_features(clip.windows)
            if len(features):
                # Use high-scoring candidate contexts as a positive bag.
                chosen = np.argsort(scores[:len(features)])[-min(8, len(features)):]
                contexts = torch.as_tensor(features[chosen], dtype=torch.float32, device=device)
                weak_contexts.append((contexts - mean) / scale)
    if weak_contexts:
        print(f"Verification weakly labelled accident recordings: {len(weak_contexts)}", flush=True)
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for indices in torch.randperm(len(labels)).split(128):
            optimizer.zero_grad()
            loss = (criterion(model(x[indices]).flatten(), labels[indices]) * weights[indices]).mean()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(indices)
        for index in torch.randperm(len(weak_contexts)).tolist():
            optimizer.zero_grad()
            weak_loss = 0.15 * nn.functional.softplus(-model(weak_contexts[index]).max())
            weak_loss.backward()
            optimizer.step()
        history.append(total / len(labels))
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"Verifier epoch {epoch + 1}/{epochs}: loss {history[-1]:.4f}", flush=True)
    return model.cpu(), mean.cpu(), scale.cpu(), history


def evaluate_method(
    clips, candidates, confirmations, checkpoint, thresholds=None, *,
    cooldown_seconds=2.0, quiet_reset_steps=0,
):
    scores, rows = [], []
    for clip, candidate, confirmation in zip(clips, candidates, confirmations, strict=True):
        if thresholds is None:
            candidate_threshold = checkpoint["threshold"]
            events = verify_scores(clip.times, candidate, candidate_threshold, checkpoint["consecutive"])
        else:
            candidate_threshold, confirmation_threshold = thresholds
            events = confirm_events(
                clip.times, candidate, confirmation, candidate_threshold, confirmation_threshold,
                cooldown_seconds=cooldown_seconds, quiet_reset_steps=quiet_reset_steps,
            )
        result = score_clip(clip.accident, clip.times[candidate >= candidate_threshold], events, 1.0)
        scores.append(result)
        rows.append({"path": str(clip.path), "split": clip.split, "accident_seconds": clip.accident,
                     "alerts": json.dumps([asdict(event) for event in events]), **asdict(result)})
    return summarize(scores), rows


def calibrate(clips, candidates, confirmations, checkpoint):
    baseline, _ = evaluate_method(clips, candidates, confirmations, checkpoint)
    choices = []
    for candidate_threshold in (0.40, 0.50, 0.60):
        for confirmation_threshold in np.arange(0.40, 0.96, 0.05):
            thresholds = (candidate_threshold, round(float(confirmation_threshold), 2))
            metrics, _ = evaluate_method(clips, candidates, confirmations, checkpoint, thresholds)
            precision, recall = metrics["precision"] or 0.0, metrics["recall"] or 0.0
            # F0.5 prioritizes precision. Keep validation false alarms at or below the old verifier.
            f05 = 1.25 * precision * recall / (0.25 * precision + recall) if precision + recall else 0.0
            within_budget = (metrics["false_positive_rate"] <= baseline["false_positive_rate"]
                             and metrics["unmatched_alerts"] <= baseline["unmatched_alerts"])
            choices.append((within_budget, recall > 0, f05, -metrics["unmatched_alerts"], recall, thresholds))
    return max(choices)[-1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Learn a precision-focused incident verifier on development clips.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--candidate", type=Path, default=Path("models/accident-event-v1.pt"))
    parser.add_argument("--weights", type=Path, default=Path("models/yolo11n.pt"))
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cuda:0 or cpu")
    parser.add_argument("--skip-unusable", action="store_true")
    args = parser.parse_args()
    if args.checkpoint.exists() or (args.run_dir / "metrics.json").exists():
        parser.error("Choose a new checkpoint and report destination.")
    if args.epochs <= 0:
        parser.error("Epochs must be positive.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    candidate = torch.load(args.candidate, weights_only=True, map_location="cpu")
    with args.weights.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != candidate["detector_sha256"]:
            parser.error("Use the original detector weights for candidate feature extraction.")
    classifier = AccidentClassifier()
    classifier.load_state_dict(candidate["model"])
    detail = "tracking_image_size" in candidate
    clips = load_clips(args.manifest, args.weights, candidate["image_size"], args.cache_dir, args.device, args.skip_unusable, detail, candidate.get("train_window"))
    parts = {split: [clip for clip in clips if clip.split == split and not clip.weak_accident] for split in ("train", "validation", "test")}
    if any(not any(clip.accident is None for clip in part) or not any(clip.accident is not None for clip in part)
           for part in parts.values()):
        raise ValueError("Each partition needs both normal and accident clips.")
    training_clips = [clip for clip in clips if clip.split == "train"]
    train_candidate = [predict_windows(classifier, clip.windows, candidate["mean"], candidate["scale"])
                       for clip in training_clips]
    model, mean, scale, history = fit_verifier(training_clips, train_candidate, args.epochs, 7491, args.device)

    def predict(part):
        first = [predict_windows(classifier, clip.windows, candidate["mean"], candidate["scale"]) for clip in part]
        second = [predict_confirmation(model, confirmation_features(clip.windows), mean, scale) for clip in part]
        return first, second

    val_first, val_second = predict(parts["validation"])
    thresholds = calibrate(parts["validation"], val_first, val_second, candidate)
    print(f"Frozen candidate/confirmation thresholds: {thresholds}", flush=True)
    with args.candidate.open("rb") as file:
        candidate_hash = hashlib.file_digest(file, "sha256").hexdigest()
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "mean": mean, "scale": scale,
                "candidate_sha256": candidate_hash, "thresholds": thresholds,
                "cooldown_seconds": 2.0, "quiet_reset_steps": 0}, args.checkpoint)

    report = {"device": args.device, "partition_counts": {key: len(value) for key, value in parts.items()},
              "weak_training_recordings": sum(clip.weak_accident for clip in training_clips),
              "candidate_threshold": thresholds[0], "confirmation_threshold": thresholds[1],
              "training_loss": history}
    rows = []
    for split in ("validation", "test"):
        first, second = (val_first, val_second) if split == "validation" else predict(parts[split])
        report[split] = {}
        for name, choice in (("previous", None), ("improved", thresholds)):
            metrics, results = evaluate_method(parts[split], first, second, candidate, choice)
            report[split][name] = metrics
            rows.extend({"method": name, **row} for row in results)
        weak = [clip for clip in clips if clip.split == split and clip.weak_accident]
        if weak:
            first, second = predict(weak)
            detected = sum(bool(confirm_events(clip.times, a, b, *thresholds)) for clip, a, b in zip(weak, first, second, strict=True))
            report[split]["weak_accident_recordings"] = len(weak)
            report[split]["weak_recording_detection_rate"] = detected / len(weak)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    (args.run_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.run_dir / "comparison.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({name: report[name] for name in ("validation", "test")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
