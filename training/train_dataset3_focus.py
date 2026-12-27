"""Improve accident image recognition with balanced Dataset3 and video replay."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from ultralytics import YOLO

from app.vision.image_evidence import ImageEvidenceClassifier
from training.train_images import CLASSES, rows_for
from training.train_vehicle_focus import save_progress
from training.train_video_images import batch_images, evaluate, predict


DATASET = Path("data/incident-focus-corpus-v1/images")
START = Path("models/accident-image-incident-focus-gpu-v1.pt")
OUTPUT = Path("models/accident-image-dataset3-focus-v1.pt")
RUN = Path("data/dataset3-focus-v1")
SOURCE_COUNTS = {"dataset3": 768, "video": 768, "dataset4": 384}


def training_pools(rows):
    pools = {}
    for source in SOURCE_COUNTS:
        for label in range(len(CLASSES)):
            pool = torch.tensor([index for index, (path, target) in enumerate(rows)
                                 if path.name.startswith(source + "_") and target == label], dtype=torch.long)
            if not len(pool):
                raise ValueError(f"Missing training examples for {source}/{CLASSES[label]}")
            pools[source, label] = pool
    return pools


def epoch_indices(pools, generator):
    batches = []
    for (source, _), pool in pools.items():
        remaining = SOURCE_COUNTS[source]
        while remaining:
            sample = pool[torch.randperm(len(pool), generator=generator)[:remaining]]
            batches.append(sample)
            remaining -= len(sample)
    indices = torch.cat(batches)
    return indices[torch.randperm(len(indices), generator=generator)]


def select_threshold(rows, probabilities, video_floor):
    candidates = []
    for threshold in np.arange(0.15, 0.86, 0.05):
        result = evaluate(rows, probabilities, float(threshold))
        video = result["video"]["balanced_accuracy"]
        score = (0.45 * result["dataset3"]["balanced_accuracy"] + 0.4 * video
                 + 0.15 * result["dataset4"]["balanced_accuracy"])
        rank = (video >= video_floor, score)
        candidates.append((rank, float(threshold), result))
    return max(candidates, key=lambda item: item[0])


def train(epochs):
    report_path = RUN / "image-metrics.json"
    if report_path.exists():
        return json.loads(report_path.read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training run.")
    RUN.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(307895)
    torch.set_num_threads(4)
    device = "cuda:0"
    classifier = YOLO(str(START), task="classify")
    model = classifier.model.to(device).float().eval()
    if tuple(model.names[index] for index in range(len(model.names))) != CLASSES:
        raise ValueError("Expected a ResQVision accident/normal classifier.")
    size = int(classifier.ckpt.get("resqvision_image_size", 320))
    train_rows, val_rows, test_rows = [rows_for(DATASET, split) for split in ("train", "val", "test")]
    targets = torch.tensor([label for _, label in train_rows], dtype=torch.long)
    pools = training_pools(train_rows)
    print(f"GPU: {torch.cuda.get_device_name(0)} | input {size}px", flush=True)
    print("Training image pools: " + ", ".join(f"{source}/{CLASSES[label]}={len(pool)}" for (source, label), pool in pools.items()), flush=True)
    print(f"Balanced examples per epoch: {2 * sum(SOURCE_COUNTS.values())}", flush=True)

    previous_report = json.loads(Path("data/incident-focus-gpu-v1/image/metrics.json").read_text(encoding="utf-8"))
    original_threshold = float(previous_report["threshold"])
    original_probabilities = predict(model, val_rows, size, device)
    original_validation = evaluate(val_rows, original_probabilities, original_threshold)
    # Keep real-camera validation performance near the existing operating point.
    video_floor = original_validation["video"]["balanced_accuracy"] - 0.02
    best_rank, best_threshold, best_validation = select_threshold(val_rows, original_probabilities, video_floor)
    baseline_rank = best_rank
    baseline_threshold = best_threshold
    best_epoch = 0
    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    print(f"Baseline validation: Dataset3 {original_validation['dataset3']['accuracy']:.2%}, real video {original_validation['video']['accuracy']:.2%}", flush=True)

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    layers = list(model.model)[-5:]
    for layer in layers:
        for parameter in layer.parameters():
            parameter.requires_grad_(True)
    backbone = [parameter for layer in layers[:-1] for parameter in layer.parameters()]
    optimizer = torch.optim.AdamW([{"params": backbone, "lr": 0.00008},
                                  {"params": layers[-1].parameters(), "lr": 0.0002}], weight_decay=0.002)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.04)
    scaler = torch.amp.GradScaler("cuda")
    generator = torch.Generator().manual_seed(307895)
    progress = RUN / "last-training.pt"
    signature = hashlib.sha256((DATASET.parent / "image-manifest.csv").read_bytes()).hexdigest()
    history, first_epoch = [], 0
    if progress.is_file():
        state = torch.load(progress, map_location="cpu", weights_only=True)
        if state["manifest_hash"] != signature:
            raise ValueError("The dataset changed since this training run started.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        generator.set_state(state["generator"])
        torch.set_rng_state(state["rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        best_state, best_rank, best_epoch, best_threshold, best_validation = (state[key] for key in
            ("best_state", "best_rank", "best_epoch", "best_threshold", "best_validation"))
        history, first_epoch = state["history"], state["epoch"]
        print(f"Resuming after epoch {first_epoch}", flush=True)

    for epoch in range(first_epoch, epochs):
        model.eval()
        for layer in layers:
            layer.train()
        losses = []
        for step, indices in enumerate(epoch_indices(pools, generator).split(16), 1):
            images = batch_images([train_rows[index][0] for index in indices], size, device, augment=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda"):
                loss = criterion(model(images), targets[indices].to(device))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
            if step % 50 == 0:
                print(f"Epoch {epoch+1}/{epochs} batch {step}/{2*sum(SOURCE_COUNTS.values())//16}: loss {np.mean(losses):.4f}", flush=True)
        rank, threshold, validation = select_threshold(val_rows, predict(model, val_rows, size, device), video_floor)
        history.append({"epoch": epoch+1, "loss": float(np.mean(losses)), "threshold": threshold, "validation": validation})
        if rank > best_rank:
            best_rank, best_epoch, best_threshold, best_validation = rank, epoch+1, threshold, validation
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        save_progress(progress, {"epoch": epoch+1, "manifest_hash": signature, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "generator": generator.get_state(),
            "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(), "history": history,
            "best_state": best_state, "best_rank": best_rank, "best_epoch": best_epoch,
            "best_threshold": best_threshold, "best_validation": best_validation})
        print(f"Epoch {epoch+1}/{epochs}: Dataset3 {validation['dataset3']['accuracy']:.2%}, "
              f"real video {validation['video']['accuracy']:.2%}, Dataset4 {validation['dataset4']['accuracy']:.2%}, best epoch {best_epoch}", flush=True)
        if epoch + 1 - best_epoch >= 6:
            break

    model.load_state_dict(best_state)
    model.cpu().eval()
    classifier.ckpt["resqvision_image_size"] = size
    classifier.save(OUTPUT)
    exported = ImageEvidenceClassifier(OUTPUT, device)
    test = evaluate(test_rows, predict(exported.model, test_rows, size, device), best_threshold)
    baseline = ImageEvidenceClassifier(START, device)
    baseline_probabilities = predict(baseline.model, test_rows, size, device)
    report = {"device": device, "model": str(OUTPUT), "best_epoch": best_epoch, "validation_improved": best_rank > baseline_rank,
              "threshold": best_threshold, "original_threshold": original_threshold, "baseline_validation": original_validation,
              "validation": best_validation, "test": test, "baseline_test": evaluate(test_rows, baseline_probabilities, original_threshold),
              "recalibrated_baseline_test": evaluate(test_rows, baseline_probabilities, baseline_threshold),
              "samples_per_epoch": {source: 2 * count for source, count in SOURCE_COUNTS.items()}, "history": history}
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"best_epoch": best_epoch, "baseline_test": report["baseline_test"], "test": test}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=18)
    args = parser.parse_args()
    report = train(args.epochs)
    # The new visual checkpoint needs to help real footage as well as Dataset3
    # before paying the cost of regenerating the video evidence cache.
    improves_real = report["validation"]["video"]["balanced_accuracy"] > report["baseline_validation"]["video"]["balanced_accuracy"]
    improves_dataset3 = report["validation"]["dataset3"]["balanced_accuracy"] > report["baseline_validation"]["dataset3"]["balanced_accuracy"]
    if report["best_epoch"] > 0 and improves_real and improves_dataset3 and not (RUN / "fusion/metrics.json").exists():
        print("Dataset3 and real-video validation improved; training the matched incident verifier.", flush=True)
        subprocess.run([sys.executable, "-u", "-m", "training.train_incident_fusion", "--images", str(OUTPUT),
                        "--regions", "data/incident-real-refinement-v1/region-detector/weights/best.pt",
                        "--manifest", "data/incident-manual-annotations-v1/manifest.csv", "--report-dir", str(RUN / "fusion"),
                        "--output", "models/incident-fusion-dataset3-focus-v1.pt"], check=True)
    print("Dataset3-focused training experiment finished.", flush=True)


if __name__ == "__main__":
    main()
