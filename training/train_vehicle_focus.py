"""Fine-tune ResQVision's vehicle model with extra emphasis on cars and trucks."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from ultralytics import YOLO

from app.vision.image_evidence import image_tensor
from app.vision.vehicle_types import VEHICLE_TYPES, VehicleTypeClassifier
from training.train_images import read_image
from training.train_vehicles import metrics, rows_for


def load_images(rows, size):
    images = torch.empty((len(rows), 3, size, size), dtype=torch.uint8)
    for index, (path, _) in enumerate(rows):
        images[index] = image_tensor(read_image(path), size).mul(255).round().to(torch.uint8)
    return images, torch.tensor([label for _, label in rows], dtype=torch.long)


@torch.inference_mode()
def predict(model, images, device):
    model.eval()
    return np.concatenate([model(batch.to(device).float().div_(255))[0].cpu().numpy() for batch in images.split(32)])


def by_source(rows, probabilities, threshold=0.0):
    labels = np.asarray([label for _, label in rows])
    results = {"combined": metrics(probabilities, labels, threshold)}
    for source in ("prior", "new"):
        mask = np.asarray([path.name.startswith(source + "_") for path, _ in rows])
        if mask.any():
            results[source] = metrics(probabilities[mask], labels[mask], threshold)
    return results


def selection_score(results):
    # Give the original traffic-crop benchmark greater weight while measuring
    # both target classes on the independently split new images.
    def score(part):
        focus = (part["per_class"]["car"]["recall"] + part["per_class"]["truck"]["recall"]) / 2
        return 0.65 * focus + 0.35 * part["accuracy"]

    return 0.6 * score(results["prior"]) + 0.4 * score(results["new"])


def augment(batch):
    # Simulate camera crops without distorting the aspect ratio of the vehicle.
    if torch.rand(1).item() < 0.5:
        batch = batch.flip(-1)
    if torch.rand(1).item() < 0.35:
        size = int(torch.randint(24, 65, (1,)).item())
        reduced = nn.functional.interpolate(batch, size=(size, size), mode="area")
        batch = nn.functional.interpolate(reduced, size=batch.shape[-2:], mode="bilinear", align_corners=False)
    return (batch * (0.85 + 0.3 * torch.rand(1).item())).clamp_(0, 1)


def save_progress(path, contents):
    temporary = path.with_suffix(".tmp")
    torch.save(contents, temporary)
    temporary.replace(path)


def train(dataset: Path, pretrained: Path, output: Path, report_dir: Path, epochs: int, batch_size: int, seed: int, device: str):
    report_path = report_dir / "metrics.json"
    if report_path.is_file():
        raise FileExistsError(f"Training already completed: {report_path}")
    if not torch.cuda.is_available() and device.startswith("cuda"):
        raise RuntimeError("CUDA is unavailable. Use the GPU Python environment.")
    report_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    print(f"Training device: {device} ({torch.cuda.get_device_name(0) if device.startswith('cuda') else 'CPU'})", flush=True)
    classifier = YOLO(str(pretrained), task="classify")
    model = classifier.model.to(device).float().eval()
    if tuple(model.names[i] for i in range(len(model.names))) != VEHICLE_TYPES:
        raise ValueError("Fine-tuning requires ResQVision's five-class vehicle checkpoint.")
    size = int(classifier.ckpt.get("resqvision_image_size", 224))
    train_rows, val_rows, test_rows = [rows_for(dataset, split) for split in ("train", "val", "test")]
    print(f"Loading {len(train_rows)} training, {len(val_rows)} validation and {len(test_rows)} test images", flush=True)
    train_images, train_labels = load_images(train_rows, size)
    val_images, val_labels = load_images(val_rows, size)
    test_images, _ = load_images(test_rows, size)
    baseline_val = by_source(val_rows, predict(model, val_images, device))
    baseline_score = selection_score(baseline_val)

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    trainable = list(model.model)[-3:]
    for layer in trainable:
        for parameter in layer.parameters():
            parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=0.00015, weight_decay=0.001)
    counts = train_labels.bincount(minlength=len(VEHICLE_TYPES)).float()
    weights = counts.sum() / (len(VEHICLE_TYPES) * counts)
    weights[VEHICLE_TYPES.index("car")] *= 1.5
    weights[VEHICLE_TYPES.index("truck")] *= 1.5
    criterion = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=0.04)
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
    generator = torch.Generator().manual_seed(seed)
    manifest_hash = hashlib.sha256((dataset / "manifest.csv").read_bytes()).hexdigest()
    checkpoint_path = report_dir / "last-training.pt"
    best_score, best_epoch = baseline_score, 0
    best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
    history = []
    start_epoch = 0
    if checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["manifest_hash"] != manifest_hash:
            raise ValueError("Prepared data changed since the previous training run.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        generator.set_state(checkpoint["generator"])
        torch.set_rng_state(checkpoint["rng"])
        best_state, best_score, best_epoch = checkpoint["best_state"], checkpoint["best_score"], checkpoint["best_epoch"]
        history = checkpoint["history"]
        start_epoch = checkpoint["epoch"]
        print(f"Resuming after epoch {start_epoch}", flush=True)

    for epoch in range(start_epoch, epochs):
        model.eval()
        for layer in trainable:
            layer.train()
        total, seen = 0.0, 0
        batches = torch.randperm(len(train_labels), generator=generator).split(batch_size)
        for indices in batches:
            if len(indices) < 2:
                continue
            batch = augment(train_images[indices].to(device).float().div_(255))
            targets = train_labels[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=torch.device(device).type, enabled=device.startswith("cuda")):
                logits = model(batch)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach()) * len(indices)
            seen += len(indices)
        validation = by_source(val_rows, predict(model, val_images, device))
        score = selection_score(validation)
        history.append({"epoch": epoch + 1, "train_loss": total / seen, "validation_score": score,
                        "prior_accuracy": validation["prior"]["accuracy"],
                        "prior_car_recall": validation["prior"]["per_class"]["car"]["recall"],
                        "prior_truck_recall": validation["prior"]["per_class"]["truck"]["recall"],
                        "new_accuracy": validation["new"]["accuracy"]})
        if score > best_score:
            best_score, best_epoch = score, epoch + 1
            best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        save_progress(checkpoint_path, {"manifest_hash": manifest_hash, "epoch": epoch + 1,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "generator": generator.get_state(), "rng": torch.get_rng_state(), "best_state": best_state,
            "best_score": best_score, "best_epoch": best_epoch, "history": history})
        print(f"Epoch {epoch + 1}/{epochs}: loss {total / seen:.4f}, prior accuracy {validation['prior']['accuracy']:.1%}, "
              f"car {validation['prior']['per_class']['car']['recall']:.1%}, truck {validation['prior']['per_class']['truck']['recall']:.1%}, "
              f"new accuracy {validation['new']['accuracy']:.1%}", flush=True)

    model.load_state_dict(best_state)
    validation_prob = predict(model, val_images, device)
    candidates = [(threshold, metrics(validation_prob, val_labels.numpy(), threshold)) for threshold in (0.4, 0.5, 0.6, 0.7, 0.8)]
    qualified = [threshold for threshold, item in candidates if item["coverage"] >= 0.6 and item["accepted_accuracy"] is not None and item["accepted_accuracy"] >= 0.85]
    threshold = min(qualified) if qualified else 0.6
    classifier.ckpt["resqvision_vehicle_threshold"] = threshold
    classifier.ckpt["resqvision_image_size"] = size
    model.cpu().eval()
    output.parent.mkdir(parents=True, exist_ok=True)
    classifier.save(output)
    # Evaluate the exported artifact and the previous model on identical held-out images.
    exported = VehicleTypeClassifier(output, device=device)
    new_test = by_source(test_rows, predict(exported.model, test_images, device), threshold)
    previous = VehicleTypeClassifier(pretrained, device=device)
    old_test = by_source(test_rows, predict(previous.model, test_images, device), previous.threshold)
    report = {"device": device, "model": str(output), "pretrained": str(pretrained), "train_images": len(train_rows),
              "focus_classes": ["car", "truck"], "best_epoch": best_epoch, "epochs": epochs,
              "threshold": threshold, "validation": by_source(val_rows, validation_prob, threshold),
              "test": new_test, "baseline_test": old_test, "baseline_validation_score": baseline_score}
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (report_dir / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print(json.dumps({"best_epoch": best_epoch, "test": new_test, "baseline_test": old_test}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--pretrained", type=Path, default=Path("models/vehicle-types-focused-real-gpu-v1.pt"))
    parser.add_argument("--output", type=Path, default=Path("models/vehicle-types-car-truck-v1.pt"))
    parser.add_argument("--report-dir", type=Path, default=Path("data/vehicle-focus-training-v1"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=307895)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 2:
        parser.error("Use positive epochs and a batch size of at least two.")
    train(args.dataset, args.pretrained, args.output, args.report_dir, args.epochs, args.batch_size, args.seed, args.device)
