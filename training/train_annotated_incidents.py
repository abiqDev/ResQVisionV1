"""Fine-tune the real-video verifier with manually annotated Dataset1 impact times."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from app.vision.incident_fusion import FusionHead, fusion_probabilities, sha256
from app.vision.learned_verification import confirm_events
from training.__main__ import load_clips
from training.train_incident_fusion import calibrate, collect, examples, score_set


BASE_MANIFEST = Path("data/focused-real-manifest.csv")
ANNOTATIONS = Path("data/dataset1-incident-annotations.csv")
BASE_FUSION = Path("models/incident-fusion-real-refinement-v1.pt")
MOTION_CACHE = Path("data/focused-real-gpu-v1/full-detail-features")
VISUAL_CACHE = Path("data/incident-real-refinement-v1/fusion/visual-cache")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def prepare_annotations(source, destination):
    manifest = read_rows(BASE_MANIFEST)
    paths = {Path(row["path"]).resolve(): row for row in manifest}
    accepted, skipped = {}, []
    for row in read_rows(source):
        seconds, frame = row["accident_seconds"].strip(), row["accident_frame"].strip()
        if not seconds and not frame:
            continue
        path = Path(row["path"]).resolve()
        base = paths.get(path)
        if base is None or base["split"] != "train" or base["label"] != "weak_accident":
            skipped.append({"path": str(path), "reason": "Outside the original weak-accident training split"})
            continue
        if row["label"] not in {"accident", "weak_accident"}:
            raise ValueError(f"Impact time supplied for a non-accident label: {path}")
        capture = cv2.VideoCapture(str(path))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if not capture.isOpened() or not math.isfinite(fps) or fps <= 0 or count <= 0:
                raise ValueError(f"Cannot validate video timing: {path}")
            if frame:
                index = int(frame)
                if not 0 <= index < count:
                    raise ValueError(f"Frame outside the video: {path}")
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, _ = capture.read()
                if not ok:
                    raise ValueError(f"Cannot read annotated frame: {path}")
                timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if not math.isfinite(timestamp) or (index > 0 and timestamp <= 0):
                    timestamp = index / fps
                if seconds and abs(float(seconds) - timestamp) > max(0.1, 2 / fps):
                    raise ValueError(f"Frame and timestamp disagree for {path}")
                seconds = seconds or str(timestamp)
            timestamp = float(seconds)
            if not math.isfinite(timestamp) or not 0 <= timestamp < count / fps:
                raise ValueError(f"Impact is outside the video: {path}")
        finally:
            capture.release()
        if path in accepted:
            raise ValueError(f"Duplicate manual annotation: {path}")
        base["label"] = "accident"
        base["accident_seconds"] = str(timestamp)
        accepted[path] = {"path": str(path), "accident_seconds": timestamp, "category": base["category"], "fps": fps}
    if not accepted:
        raise ValueError("No usable manual annotations were found in the original training split.")
    with destination.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    print(f"Using {len(accepted)} manually timed training recordings; {len(skipped)} annotations excluded.", flush=True)
    return accepted, skipped


def manual_examples(items, name, category_by_path=None):
    features, labels, weights = [], [], []
    usable = []
    for item in items:
        matrix = getattr(item, name)
        times = item.clip.times[:len(matrix)]
        offset = np.abs(times - item.clip.accident)
        positive = offset <= 0.800001
        negative = offset >= 1.4
        if not positive.any():
            print(f"{name}: no complete impact context for {item.clip.path.name}", flush=True)
            continue
        use = positive | negative
        features.append(matrix[use])
        labels.append(positive[use].astype(np.float32))
        weights.append(np.where(negative[use], 1.5, 1.0).astype(np.float32))
        usable.append({"video": item.clip.path.name, "positive_windows": int(positive.sum()), "negative_windows": int(negative.sum())})
        if category_by_path is not None:
            usable[-1]["category"] = category_by_path[item.clip.path]
    if not features:
        raise ValueError(f"No usable manually timed {name} examples.")
    if category_by_path is not None:
        # Temper the dominant collision category while retaining all of its examples.
        counts = Counter(item["category"] for item in usable)
        factors = [math.sqrt(len(usable) / (len(counts) * counts[item["category"]])) for item in usable]
        normalization = sum(len(weight) * factor for weight, factor in zip(weights, factors, strict=True)) / sum(map(len, weights))
        weights = [weight * (factor / normalization) for weight, factor in zip(weights, factors, strict=True)]
    return np.concatenate(features), np.concatenate(labels), np.concatenate(weights), usable


def fit_head(previous, replay, manual, validation, name, device, epochs, manual_interval=16, manual_weight=0.15,
             category_by_path=None):
    train_x, train_y, weights, _ = examples(replay, name)
    new_x, new_y, new_weights, usable = manual_examples(manual, name, category_by_path)
    val_x, val_y, _, _ = examples(validation, name)
    mean, scale = previous["mean"].to(device), previous["scale"].to(device)
    train_x, train_y, weights, new_x, new_y, new_weights, val_x, val_y = [
        torch.as_tensor(array, dtype=torch.float32, device=device)
        for array in (train_x, train_y, weights, new_x, new_y, new_weights, val_x, val_y)
    ]
    train_x, new_x, val_x = ((matrix - mean) / scale for matrix in (train_x, new_x, val_x))
    model = FusionHead(len(mean)).to(device)
    model.load_state_dict(previous["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00015, weight_decay=0.01)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weights[train_y == 0].sum() / weights[train_y == 1].sum(), reduction="none")
    model.eval()
    with torch.no_grad():
        best_loss = float(criterion(model(val_x).flatten(), val_y).mean())
    best_epoch = 0
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    history = [{"epoch": 0, "validation_loss": best_loss}]
    print(f"{name}: {len(train_y)} replay contexts and {len(new_y)} manually timed contexts", flush=True)

    for epoch in range(epochs):
        model.train()
        for step, indices in enumerate(torch.randperm(len(train_y)).split(256)):
            optimizer.zero_grad(set_to_none=True)
            loss = (criterion(model(train_x[indices]).flatten(), train_y[indices]) * weights[indices]).mean()
            # Reinforce scarce timing labels while replaying the larger corpus.
            if step % manual_interval == 0:
                manual_loss = (criterion(model(new_x).flatten(), new_y) * new_weights).mean()
                loss = loss + manual_weight * manual_loss
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            value = float(criterion(model(val_x).flatten(), val_y).mean())
        history.append({"epoch": epoch + 1, "validation_loss": value})
        if value < best_loss:
            best_loss, best_epoch = value, epoch + 1
            best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        print(f"{name} epoch {epoch+1}/{epochs}: validation loss {value:.4f}, best epoch {best_epoch}", flush=True)
    return {"model": best_state, "mean": mean.cpu(), "scale": scale.cpu()}, history, best_epoch, usable


def predictions(checkpoint, items):
    result = []
    for name in ("candidate", "verifier"):
        values = checkpoint[name]
        model = FusionHead(len(values["mean"]))
        model.load_state_dict(values["model"])
        result.append([fusion_probabilities(model, getattr(item, name), values["mean"], values["scale"]) for item in items])
    return result


def diagnostics(checkpoint, items):
    first, second = predictions(checkpoint, items)
    policy = checkpoint["policy"]
    return [{"video": item.clip.path.name, "annotated_impact_seconds": item.clip.accident,
             "predicted_contact_seconds": [event.contact_time for event in confirm_events(
                 item.clip.times, candidate, confirmation, *policy["thresholds"],
                 cooldown_seconds=policy["cooldown_seconds"], quiet_reset_steps=policy["quiet_reset_steps"])]}
            for item, candidate, confirmation in zip(items, first, second, strict=True)]


def train(report_dir, output, annotations, epochs):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this run.")
    if (report_dir / "metrics.json").exists():
        raise FileExistsError("Choose a new output directory for another annotation experiment.")
    torch.manual_seed(307895)
    torch.set_num_threads(4)
    report_dir.mkdir(parents=True, exist_ok=True)
    manifest = report_dir / "manifest.csv"
    annotated, skipped = prepare_annotations(annotations, manifest)
    previous = torch.load(BASE_FUSION, weights_only=True, map_location="cpu")
    paths = {name: Path(item["path"]) for name, item in previous["evidence"].items()}
    for name, path in paths.items():
        if sha256(path) != previous["evidence"][name]["sha256"]:
            raise ValueError(f"Checkpoint mismatch for {name}")
    clips = load_clips(manifest, paths["detector"], 1280, MOTION_CACHE, "cuda:0", True, True)
    evidence, candidate, _, _ = collect(clips, paths, VISUAL_CACHE, "cuda:0")
    manual = [item for item in evidence if item.clip.path in annotated and not item.clip.weak_accident]
    replay = [item for item in evidence if item.clip.split == "train" and item.clip.path not in annotated]
    parts = {name: [item for item in evidence if item.clip.split == name and not item.clip.weak_accident] for name in ("validation", "test")}
    if not manual or any(not part for part in parts.values()):
        raise ValueError("The manual recordings or independent evaluation recordings are unavailable.")
    checkpoint = {"evidence": previous["evidence"]}
    report = {"device": "cuda:0", "source_model": str(BASE_FUSION), "annotations_sha256": sha256(annotations),
              "annotations": list(annotated.values()), "skipped": skipped, "used_training_clips": len(manual), "heads": {}, "splits": {}}
    for name in ("candidate", "verifier"):
        checkpoint[name], history, best_epoch, usable = fit_head(previous[name], replay, manual, parts["validation"], name, "cuda:0", epochs)
        report["heads"][name] = {"best_epoch": best_epoch, "history": history, "manual_examples": usable}
    validation = parts["validation"]
    before_validation = score_set(validation, *predictions(previous, validation), candidate, previous["policy"])
    checkpoint["policy"] = calibrate(validation, *predictions(checkpoint, validation), candidate, before_validation)
    for split, items in parts.items():
        report["splits"][split] = {"previous": score_set(items, *predictions(previous, items), candidate, previous["policy"]),
                                  "fine_tuned_same_policy": score_set(items, *predictions(checkpoint, items), candidate, previous["policy"]),
                                  "fine_tuned": score_set(items, *predictions(checkpoint, items), candidate, checkpoint["policy"])}
    report["policy"] = checkpoint["policy"]
    report["training_clip_diagnostics"] = {"previous": diagnostics(previous, manual), "fine_tuned": diagnostics(checkpoint, manual)}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(output)
    (report_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"splits": report["splits"], "training_clip_diagnostics": report["training_clip_diagnostics"]}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, default=ANNOTATIONS)
    parser.add_argument("--report-dir", type=Path, default=Path("data/incident-manual-annotations-v1"))
    parser.add_argument("--output", type=Path, default=Path("models/incident-fusion-manual-annotations-v1.pt"))
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    train(args.report_dir, args.output, args.annotations, args.epochs)
