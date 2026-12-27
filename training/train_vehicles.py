"""Fine-tune the five-class vehicle classification head and evaluate held-out crops."""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from ultralytics import YOLO

from app.vision.vehicle_types import VEHICLE_TYPES, VehicleTypeClassifier
from training.train_images import extract_features, fit_head, read_image


def rows_for(dataset: Path, split: str):
    return [(path, index) for index, label in enumerate(VEHICLE_TYPES)
            for path in sorted((dataset / split / label).glob("*.jpg"))]


def metrics(probabilities, labels, threshold: float = 0.0):
    probabilities, actual = np.asarray(probabilities), np.asarray(labels)
    predictions = probabilities.argmax(1)
    accepted = probabilities.max(1) >= threshold
    confusion = np.zeros((len(VEHICLE_TYPES), len(VEHICLE_TYPES)), dtype=int)
    for true, predicted in zip(actual, predictions, strict=True):
        confusion[true, predicted] += 1
    per_class = {}
    for index, label in enumerate(VEHICLE_TYPES):
        tp = int(confusion[index, index])
        per_class[label] = {"images": int(confusion[index].sum()), "precision": tp / max(1, int(confusion[:, index].sum())),
                            "recall": tp / max(1, int(confusion[index].sum()))}
    return {"images": len(actual), "accuracy": float((predictions == actual).mean()),
            "coverage": float(accepted.mean()), "accepted_accuracy": float((predictions[accepted] == actual[accepted]).mean()) if accepted.any() else None,
            "per_class": per_class, "confusion_matrix": confusion.tolist()}


def train(dataset: Path, pretrained: Path, output: Path, report_dir: Path, epochs: int, seed: int, threads: int,
          extra_training: list[Path] | None = None, corrections: Path | None = None, low_resolution: bool = False, device: str = "cpu", extra_limit_per_class: int | None = None):
    if output.exists() or report_dir.exists():
        raise FileExistsError("Choose new output and report destinations.")
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    classifier = YOLO(str(pretrained), task="classify")
    model = classifier.model.to(device).float().eval()
    train_rows, val_rows, test_rows = [rows_for(dataset, split) for split in ("train", "val", "test")]
    rng = random.Random(seed)
    for extra in extra_training or []:
        extra_rows = rows_for(extra, "train")
        if extra_limit_per_class:
            for category in range(len(VEHICLE_TYPES)):
                selected = [row for row in extra_rows if row[1] == category]
                train_rows.extend(rng.sample(selected, min(extra_limit_per_class, len(selected))))
        else:
            train_rows.extend(extra_rows)
    correction_rows = rows_for(corrections, "train") if corrections else []
    training_count = len(train_rows) + len(correction_rows)
    # Repeated observations deliberately emphasize manually corrected traffic-camera examples.
    train_rows.extend(correction_rows * 3)
    if any(len({label for _, label in rows}) != len(VEHICLE_TYPES) for rows in (train_rows, val_rows, test_rows)):
        raise ValueError("All three splits must include all five vehicle categories.")
    print("Extracting vehicle training features", flush=True)
    train_x, train_y = extract_features(model, train_rows, augment=True, low_resolution=low_resolution)
    print("Extracting validation features", flush=True)
    val_x, val_y = extract_features(model, val_rows)
    weight, bias, best_epoch, history = fit_head(train_x, train_y, val_x, val_y, epochs, seed,
        score_function=lambda logits, labels: {"accuracy": float((logits.argmax(1) == labels).float().mean())},
        balance_classes=bool(extra_training or correction_rows), device=device)
    model.cpu()
    head = model.model[-1]
    head.linear = nn.Linear(weight.shape[1], len(VEHICLE_TYPES))
    with torch.no_grad():
        head.linear.weight.copy_(weight)
        head.linear.bias.copy_(bias)
        validation_prob = (val_x @ weight.T + bias).softmax(1).numpy()
    threshold_candidates = [(value, metrics(validation_prob, val_y.numpy(), value)) for value in (0.4, 0.5, 0.6, 0.7, 0.8)]
    qualified = [(value, result) for value, result in threshold_candidates if result["coverage"] >= 0.6 and result["accepted_accuracy"] >= 0.85]
    threshold = min(qualified, key=lambda pair: pair[0])[0] if qualified else 0.6
    model.names = dict(enumerate(VEHICLE_TYPES))
    model.yaml["nc"] = len(VEHICLE_TYPES)
    model.eval()
    classifier.ckpt["resqvision_image_size"] = 224
    classifier.ckpt["resqvision_vehicle_threshold"] = threshold
    output.parent.mkdir(parents=True, exist_ok=True)
    classifier.save(output)
    exported = VehicleTypeClassifier(output, device=device)

    def evaluate(rows):
        predictions = []
        for start in range(0, len(rows), 16):
            predictions.append(exported.predict([read_image(path) for path, _ in rows[start:start + 16]]))
        return np.concatenate(predictions)

    validation = evaluate(val_rows)
    test = evaluate(test_rows)
    report = {"model": str(output), "device": device, "method": "pretrained YOLO11n features and trained five-class head", "classes": list(VEHICLE_TYPES),
              "train_images": training_count, "correction_images": len(correction_rows), "low_resolution_augmentation": low_resolution,
              "epochs": epochs, "best_epoch": best_epoch, "confidence_threshold": threshold,
              "validation": metrics(validation, [label for _, label in val_rows], threshold),
              "test": metrics(test, [label for _, label in test_rows], threshold)}
    report_dir.mkdir(parents=True)
    (report_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (report_dir / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    with (report_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "actual", "predicted", "confidence", "accepted"])
        for (path, label), probability in zip(test_rows, test, strict=True):
            writer.writerow([path.name, VEHICLE_TYPES[label], VEHICLE_TYPES[int(probability.argmax())], float(probability.max()), bool(probability.max() >= threshold)])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--pretrained", type=Path, default=Path("models/yolo11n-cls.pt"))
    parser.add_argument("--output", type=Path, default=Path("models/vehicle-types-v1.pt"))
    parser.add_argument("--report-dir", type=Path, default=Path("data/vehicle-training-v1"))
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=307895)
    parser.add_argument("--extra-training", type=Path, action="append", help="Additional training-only dataset directory.")
    parser.add_argument("--corrections", type=Path, help="Manually labelled training-only traffic-camera vehicle crops.")
    parser.add_argument("--low-resolution", action="store_true", help="Augment training crops with simulated low-resolution observations.")
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cuda:0 or cpu")
    parser.add_argument("--extra-limit-per-class", type=int, help="Limit each extra dataset to this many crops per class.")
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error("Epochs and threads must be positive.")
    print(json.dumps(train(args.dataset, args.pretrained, args.output, args.report_dir, args.epochs, args.seed, args.threads,
                           args.extra_training, args.corrections, args.low_resolution, args.device, args.extra_limit_per_class), indent=2))
