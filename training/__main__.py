import argparse
import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import cv2
import torch
from torch import nn

from app.vision.learned import (
    AccidentClassifier, SAMPLE_FPS, WINDOW_STEPS, extract_windows, predict_windows, verify_scores,
)
from app.vision.video import YoloByteTracker
from evaluation.metrics import score_clip, summarize


@dataclass
class Clip:
    path: Path
    split: str
    accident: float | None
    times: np.ndarray
    windows: np.ndarray
    weak_accident: bool = False


def save_feature_cache(target: Path, times, windows) -> None:
    temporary = target.with_suffix(".tmp")
    with temporary.open("wb") as file:
        np.savez_compressed(file, times=times, windows=windows)
    temporary.replace(target)


def load_clips(manifest: Path, weights: Path, image_size: int, cache: Path, device: str = "cpu", skip_unusable: bool = False, detail: bool = False, train_window: float | None = None) -> list[Clip]:
    cache.mkdir(parents=True, exist_ok=True)
    with weights.open("rb") as file:
        weight_hash = hashlib.file_digest(file, "sha256").hexdigest()
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    clips = []
    groups = {}
    failures = []
    early_training_labels = []
    tracker = None
    for index, row in enumerate(rows, 1):
        path = Path(row["path"]).resolve(strict=True)
        split, group = row["split"], row["source_group"]
        if split not in {"train", "validation", "test"} or groups.setdefault(group, split) != split:
            raise ValueError("A source group crosses dataset partitions.")
        accident = float(row["accident_seconds"]) if row["label"] == "accident" else None
        if row["label"] not in {"accident", "normal", "weak_accident"} or (accident is not None and not np.isfinite(accident)):
            raise ValueError(f"Invalid label for {path}")
        stat = path.stat()
        identity = (str(path), stat.st_size, stat.st_mtime_ns, weight_hash, image_size, SAMPLE_FPS, WINDOW_STEPS)
        if detail:
            identity += ("detail-presentation-timestamp",)
        start, end = 0.0, None
        if train_window and split == "train" and row["label"] != "weak_accident" and not detail:
            if accident is not None:
                start, end = max(0.0, accident - train_window + 3.0), accident + 3.0
            else:
                end = train_window
        full_key = hashlib.sha256(repr(identity).encode()).hexdigest()
        if end is not None:
            identity += ("training-range", start, end)
        key = hashlib.sha256(repr(identity).encode()).hexdigest()
        target = cache / f"{key}.npz"
        # Old full-length caches can supply the same training interval without
        # rerunning the detector; the first window has its original history.
        full_target = cache / f"{full_key}.npz"
        if not target.is_file() and full_target.is_file() and end is not None:
            with np.load(full_target, allow_pickle=False) as data:
                mask = (data["times"] >= start + (WINDOW_STEPS - 1) / SAMPLE_FPS) & (data["times"] <= end)
                if mask.any():
                    save_feature_cache(target, data["times"][mask], data["windows"][mask])
        if target.is_file():
            with np.load(target, allow_pickle=False) as data:
                times, windows = data["times"], data["windows"]
        else:
            try:
                if detail:
                    from app.review.tracking import collect_review_tracks
                    from app.vision.detail_tracking import DetailTracker
                    from app.vision.detail_prediction import detailed_windows

                    if tracker is None:
                        tracker = DetailTracker(weights, device=device, image_size=image_size)
                    tracker.reset()
                    observations = collect_review_tracks(path, weights, device=device, tracker=tracker,
                                                        batch_size=4 if device.startswith("cuda") else 1, observe_stability=False)
                    times, windows = detailed_windows(path, observations)
                else:
                    if tracker is None:
                        tracker = YoloByteTracker(weights, device=device, image_size=image_size)
                    tracker.reset()
                    times, windows = extract_windows(path, tracker, start_seconds=start, end_seconds=end)
                save_feature_cache(target, times, windows)
            except (ValueError, cv2.error) as error:
                if not skip_unusable:
                    raise
                failures.append({"path": str(path), "reason": str(error)})
                print(f"[{index}/{len(rows)}] skipped {path.name}: {error}", flush=True)
                continue
        if accident is not None and times[-1] < accident:
            if not skip_unusable:
                raise ValueError(f"Annotation is outside decoded footage: {path}")
            failures.append({"path": str(path), "reason": "Annotation is outside decoded footage"})
            continue
        weak = row["label"] == "weak_accident"
        if split == "train" and accident is not None and not np.any((times >= accident) & (times <= accident + 1.2)):
            # A crash before the first complete history window still supplies
            # a positive recording label, but no precise positive window.
            weak = True
            early_training_labels.append(str(path))
        clips.append(Clip(path, split, accident, times, windows, weak))
        print(f"[{index}/{len(rows)}] {split} {path.name}: {len(times)} windows", flush=True)
    if skip_unusable:
        (cache / "unusable.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
        (cache / "early-training-labels.json").write_text(json.dumps(early_training_labels, indent=2), encoding="utf-8")
    return clips


def training_examples(clips: list[Clip]):
    inputs, outputs = [], []
    for clip in clips:
        if clip.split != "train" or clip.weak_accident:
            continue
        if clip.accident is None:
            inputs.append(clip.windows)
            outputs.append(np.zeros(len(clip.times)))
        else:
            positive = (clip.times >= clip.accident) & (clip.times <= clip.accident + 1.2)
            negative = clip.times <= clip.accident - 0.75
            inputs.append(clip.windows[positive | negative])
            outputs.append(positive[positive | negative].astype(np.float32))
    x = torch.as_tensor(np.concatenate(inputs), dtype=torch.float32)
    y = torch.as_tensor(np.concatenate(outputs), dtype=torch.float32)
    if y.sum() == 0 or y.sum() == len(y):
        raise ValueError("Training requires positive and negative windows.")
    return x, y


def fit(clips, epochs, seed, device="cpu"):
    torch.manual_seed(seed)
    x, y = training_examples(clips)
    x, y = x.to(device), y.to(device)
    mean = x.mean(dim=(0, 1))
    scale = x.std(dim=(0, 1)).clamp_min(1e-3)
    normalized = (x - mean) / scale
    model = AccidentClassifier().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    positive_weight = (len(y) - y.sum()) / y.sum()
    loss_function = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    print(f"Training examples: {len(y)} ({int(y.sum())} accident windows)", flush=True)
    history = []
    weak_clips = [clip for clip in clips if clip.split == "train" and clip.weak_accident]
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for indices in torch.randperm(len(y)).split(128):
            optimizer.zero_grad()
            loss = loss_function(model(normalized[indices]).flatten(), y[indices])
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(indices)
        # A clip-level crash label establishes that at least one window is positive.
        # Do not invent an accident timestamp or mark every frame as a crash.
        for index in torch.randperm(len(weak_clips)).tolist():
            clip = weak_clips[index]
            examples = torch.as_tensor(clip.windows, dtype=torch.float32, device=device)
            optimizer.zero_grad()
            peak = model((examples - mean) / scale).max()
            weak_loss = nn.functional.softplus(-peak) * 0.25
            weak_loss.backward()
            optimizer.step()
        history.append(total / len(y))
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch + 1}/{epochs}: loss {history[-1]:.4f}", flush=True)
    return model.cpu(), mean.cpu(), scale.cpu(), history


def evaluate(clips, probabilities, threshold, consecutive):
    rows, scores = [], []
    for clip, values in zip(clips, probabilities, strict=True):
        events = verify_scores(clip.times, values, threshold, consecutive)
        score = score_clip(clip.accident, clip.times[values >= threshold], events, 1.0)
        scores.append(score)
        rows.append({
            "path": str(clip.path), "split": clip.split, "accident_seconds": clip.accident,
            "alerts": json.dumps([asdict(event) for event in events]), **asdict(score),
        })
    return summarize(scores), rows


def calibrate(clips, probabilities):
    choices = []
    for threshold in np.arange(0.20, 0.96, 0.05):
        for consecutive in (2, 3):
            metrics, _ = evaluate(clips, probabilities, float(threshold), consecutive)
            precision, recall = metrics["precision"] or 0, metrics["recall"] or 0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
            choices.append((f1, recall, -metrics["unmatched_alerts"], float(threshold), consecutive))
    _, _, _, threshold, consecutive = max(choices)
    return round(threshold, 2), consecutive


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and calibrate the temporal accident classifier.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("models/yolo11n.pt"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=2729)
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cuda:0 or cpu")
    parser.add_argument("--cache-dir", type=Path, help="Reuse existing cached video features.")
    parser.add_argument("--skip-unusable", action="store_true", help="Report unreadable or too-short clips separately.")
    parser.add_argument("--detail", action="store_true", help="Use detailed tracking and presentation timestamps.")
    parser.add_argument("--train-window", type=float, help="Limit supervised training clips to a contact-centred window; evaluate complete clips.")
    args = parser.parse_args()
    if args.checkpoint.exists() or (args.run_dir / "metrics.json").exists():
        parser.error("Choose a new checkpoint and report destination.")
    if args.epochs <= 0 or args.image_size <= 0:
        parser.error("Epochs and image size must be positive.")
    if args.train_window is not None and args.train_window < 6:
        parser.error("Use a training window of at least 6 seconds.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.detail:
        from app.review.tracking import TRACKING_IMAGE_SIZE
        args.image_size = TRACKING_IMAGE_SIZE
    args.run_dir.mkdir(parents=True, exist_ok=True)
    clips = load_clips(args.manifest, args.weights, args.image_size, args.cache_dir or args.run_dir / "features", args.device, args.skip_unusable, args.detail, args.train_window)
    parts = {name: [clip for clip in clips if clip.split == name and not clip.weak_accident] for name in ("train", "validation", "test")}
    if any(not part or not any(clip.accident is None for clip in part) or not any(clip.accident is not None for clip in part)
           for part in parts.values()):
        raise ValueError("Every partition requires accident and normal clips.")
    model, mean, scale, history = fit([clip for clip in clips if clip.split == "train"], args.epochs, args.seed, args.device)
    validation_scores = [predict_windows(model, clip.windows, mean, scale) for clip in parts["validation"]]
    threshold, consecutive = calibrate(parts["validation"], validation_scores)
    print(f"Frozen verification settings: threshold={threshold}, consecutive={consecutive}", flush=True)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with args.weights.open("rb") as file:
        detector_hash = hashlib.file_digest(file, "sha256").hexdigest()
    checkpoint = {
        "model": model.state_dict(), "mean": mean, "scale": scale, "threshold": threshold,
        "consecutive": consecutive, "image_size": args.image_size, "detector_sha256": detector_hash,
    }
    if args.detail:
        checkpoint.update(tracking_image_size=args.image_size, time_basis="presentation_timestamp")
    if args.train_window is not None:
        checkpoint["train_window"] = args.train_window
    torch.save(checkpoint, args.checkpoint)

    report = {
        "seed": args.seed,
        "device": args.device,
        "epochs": args.epochs,
        "sample_fps": SAMPLE_FPS,
        "window_steps": WINDOW_STEPS,
        "image_size": args.image_size,
        "train_window": args.train_window,
        "partition_counts": {name: len(part) for name, part in parts.items()},
        "weak_training_clips": sum(clip.weak_accident and clip.split == "train" for clip in clips),
        "training_loss": history,
        "threshold": threshold,
        "consecutive": consecutive,
    }
    all_rows = []
    for name in ("validation", "test"):
        probabilities = validation_scores if name == "validation" else [
            predict_windows(model, clip.windows, mean, scale) for clip in parts[name]
        ]
        report[name], rows = evaluate(parts[name], probabilities, threshold, consecutive)
        all_rows.extend(rows)
        weak = [clip for clip in clips if clip.split == name and clip.weak_accident]
        if weak:
            detected = sum(bool(verify_scores(clip.times, predict_windows(model, clip.windows, mean, scale), threshold, consecutive)) for clip in weak)
            report[name]["weak_accident_clips"] = len(weak)
            report[name]["weak_clip_detection_rate"] = detected / len(weak)
    (args.run_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.run_dir / "predictions.csv").open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    print(json.dumps({name: report[name] for name in ("validation", "test")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
