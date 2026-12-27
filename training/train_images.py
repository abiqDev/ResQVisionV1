"""Train and evaluate a two-class accident image model using pretrained YOLO11 features."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from ultralytics import YOLO

from app.vision.image_evidence import IMAGE_SIZE, ImageEvidenceClassifier, image_tensor


CLASSES = ("accident", "normal")


def rows_for(dataset: Path, split: str):
    return [(path, index) for index, label in enumerate(CLASSES)
            for path in sorted((dataset / split / label).glob("*.jpg"))]


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return image


def extract_features(model, rows, augment: bool = False, batch_size: int = 16, image_size: int = IMAGE_SIZE, low_resolution: bool = False):
    features, labels = [], []
    head = model.model[-1]
    captured = []
    hook = head.linear.register_forward_pre_hook(lambda _, args: captured.append(args[0].detach().cpu()))
    try:
        with torch.inference_mode():
            for start in range(0, len(rows), batch_size):
                batch, targets = [], []
                for path, label in rows[start:start + batch_size]:
                    frame = read_image(path)
                    batch.append(image_tensor(frame, image_size))
                    targets.append(label)
                    if augment:
                        batch.append(image_tensor(cv2.flip(frame, 1), image_size))
                        targets.append(label)
                    if low_resolution:
                        # Simulate the small vehicle regions captured by traffic cameras.
                        height, width = frame.shape[:2]
                        scale = min(1.0, 32 / min(height, width))
                        reduced = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
                        batch.append(image_tensor(reduced, image_size))
                        targets.append(label)
                model(torch.stack(batch).to(next(model.parameters()).device))
                features.append(captured.pop())
                labels.extend(targets)
                if start % (batch_size * 10) == 0:
                    print(f"Extracted {min(start + batch_size, len(rows))}/{len(rows)} images", flush=True)
    finally:
        hook.remove()
    return torch.cat(features), torch.tensor(labels)


def metrics(probabilities, labels, threshold: float = 0.5) -> dict:
    actual = np.asarray(labels) == 0
    predicted = np.asarray(probabilities) >= threshold
    tp = int((actual & predicted).sum())
    tn = int((~actual & ~predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    specificity = tn / max(1, tn + fp)
    return {"images": len(actual), "accuracy": (tp + tn) / len(actual), "precision": precision,
            "recall": recall, "specificity": specificity, "f1": 2 * precision * recall / max(1e-9, precision + recall),
            "balanced_accuracy": (recall + specificity) / 2, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def fit_head(train_x, train_y, val_x, val_y, epochs: int, seed: int, score_function=None, balance_classes: bool = False, device: str = "cpu", weak_bags=None):
    train_x, train_y, val_x, val_y = (tensor.to(device) for tensor in (train_x, train_y, val_x, val_y))
    # Standardize the cached feature vectors, then fold the transform into the exported linear head.
    mean = train_x.mean(0)
    scale = train_x.std(0).clamp_min(0.01)
    train_x, val_x = (train_x - mean) / scale, (val_x - mean) / scale
    head = nn.Linear(train_x.shape[1], int(train_y.max()) + 1).to(device)
    if score_function is None:
        score_function = lambda logits, labels: metrics(logits.softmax(1)[:, 0].numpy(), labels.numpy())
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.05)
    counts = train_y.bincount().float()
    class_weights = counts.sum() / (len(counts) * counts) if balance_classes else None
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    generator = torch.Generator().manual_seed(seed)
    best, best_loss, history = None, float("inf"), []
    if weak_bags:
        normalized_bags = [(bag.to(device) - mean) / scale for bag in weak_bags]
        bag_lengths = torch.tensor([len(bag) for bag in normalized_bags], device=device)
        padded_bags = nn.utils.rnn.pad_sequence(normalized_bags, batch_first=True)
        bag_mask = torch.arange(padded_bags.shape[1], device=device)[None, :] < bag_lengths[:, None]
    for epoch in range(epochs):
        head.train()
        losses = []
        for idx in torch.randperm(len(train_y), generator=generator).split(64):
            logits = head(train_x[idx])
            loss = criterion(logits, train_y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        if weak_bags:
            for idx in torch.randperm(len(weak_bags), generator=generator).split(32):
                logits = head(padded_bags[idx])
                margin = (logits[..., 0] - logits[..., 1]).masked_fill(~bag_mask[idx], -torch.inf)
                loss = 0.25 * nn.functional.softplus(-margin.max(dim=1).values).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        head.eval()
        with torch.no_grad():
            logits = head(val_x)
            val_loss = float(nn.functional.cross_entropy(logits, val_y))
            val_metrics = score_function(logits.cpu(), val_y.cpu())
        history.append({"epoch": epoch + 1, "train_loss": sum(losses) / len(losses), "val_loss": val_loss, **val_metrics})
        if val_loss < best_loss:
            best_loss = val_loss
            best = {"weight": head.weight.detach().clone(), "bias": head.bias.detach().clone(), "epoch": epoch + 1}
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch + 1}/{epochs}: val accuracy {val_metrics['accuracy']:.1%}, loss {val_loss:.4f}", flush=True)
    weight = best["weight"] / scale
    bias = best["bias"] - weight @ mean
    return weight.cpu(), bias.cpu(), best["epoch"], history


def train(dataset: Path, pretrained: Path, output: Path, report_dir: Path, epochs: int, seed: int, threads: int, image_size: int, device: str = "cpu", weak_dataset: Path | None = None) -> dict:
    if output.exists() or report_dir.exists():
        raise FileExistsError("Choose a new output checkpoint and report directory.")
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    classifier = YOLO(str(pretrained), task="classify")
    model = classifier.model.to(device).float().eval()
    train_rows, val_rows, test_rows = [rows_for(dataset, split) for split in ("train", "val", "test")]
    if any(len({label for _, label in rows}) != len(CLASSES) for rows in (train_rows, val_rows, test_rows)):
        raise ValueError("All three dataset splits must contain accident and normal images.")
    print("Extracting training features (including horizontal flips)", flush=True)
    train_x, train_y = extract_features(model, train_rows, augment=True, image_size=image_size)
    print("Extracting validation features", flush=True)
    val_x, val_y = extract_features(model, val_rows, image_size=image_size)
    weak_bags = []
    if weak_dataset:
        groups = [sorted(folder.glob("*.jpg")) for folder in sorted((weak_dataset / "train").iterdir()) if folder.is_dir()]
        groups = [group for group in groups if group]
        if groups:
            print("Extracting clip-level accident image bags", flush=True)
            weak_x, _ = extract_features(model, [(path, 0) for group in groups for path in group], image_size=image_size)
            weak_bags = list(weak_x.split([len(group) for group in groups]))
    weight, bias, best_epoch, history = fit_head(train_x, train_y, val_x, val_y, epochs, seed, device=device, weak_bags=weak_bags)
    model.cpu()
    head = model.model[-1]
    head.linear = nn.Linear(weight.shape[1], len(CLASSES))
    with torch.no_grad():
        head.linear.weight.copy_(weight)
        head.linear.bias.copy_(bias)
    model.names = dict(enumerate(CLASSES))
    model.yaml["nc"] = len(CLASSES)
    model.eval()
    classifier.ckpt["resqvision_image_size"] = image_size
    output.parent.mkdir(parents=True, exist_ok=True)
    classifier.save(output)
    # Reload the actual exported model so the report measures the artifact used by ResQVision.
    evidence = ImageEvidenceClassifier(output, device=device)
    report_dir.mkdir(parents=True)

    def evaluate(rows):
        probabilities = []
        for start in range(0, len(rows), 16):
            probabilities.extend(evidence.predict([read_image(path) for path, _ in rows[start:start + 16]]))
        return probabilities, [label for _, label in rows]

    validation_prob, validation_labels = evaluate(val_rows)
    # Select the operating threshold using only validation predictions.
    thresholds = [round(value, 2) for value in np.arange(0.05, 0.96, 0.05)]
    threshold = max(thresholds, key=lambda value: (metrics(validation_prob, validation_labels, value)["balanced_accuracy"], -abs(value - 0.5)))
    test_prob, test_labels = evaluate(test_rows)
    report = {"model": str(output), "pretrained": str(pretrained), "device": device, "image_size": image_size, "method": "frozen YOLO11n classification backbone and trained linear head",
              "seed": seed, "train_images": len(train_rows), "best_epoch": best_epoch, "epochs": epochs,
              "threshold": threshold, "validation": metrics(validation_prob, validation_labels, threshold),
              "test": metrics(test_prob, test_labels, threshold), "test_at_0_5": metrics(test_prob, test_labels)}
    for split, rows, probabilities, labels in (("validation", val_rows, validation_prob, validation_labels), ("test", test_rows, test_prob, test_labels)):
        source_results = {}
        for source in ("video", "dataset3", "dataset4", "dataset4test"):
            selected = [index for index, (path, _) in enumerate(rows) if path.name.startswith(source + "_")]
            if selected and len({labels[index] for index in selected}) == len(CLASSES):
                source_results[source] = metrics(np.asarray(probabilities)[selected], np.asarray(labels)[selected], threshold)
        if source_results:
            report[split + "_by_source"] = source_results
    if weak_dataset:
        report["weak_training_recordings"] = len(weak_bags)
        for split, name in (("val", "validation"), ("test", "test")):
            groups = [sorted(folder.glob("*.jpg")) for folder in sorted((weak_dataset / split).iterdir()) if folder.is_dir()]
            groups = [group for group in groups if group]
            if groups:
                positives = sum(max(evidence.predict([read_image(path) for path in group])) >= threshold for group in groups)
                report[name]["weak_accident_recordings"] = len(groups)
                report[name]["weak_recording_detection_rate"] = positives / len(groups)
    (report_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (report_dir / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    with (report_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "actual", "accident_probability", "prediction"])
        for (path, label), probability in zip(test_rows, test_prob, strict=True):
            writer.writerow([str(path.relative_to(dataset)), CLASSES[label], round(probability, 6), CLASSES[int(probability < threshold)]])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--pretrained", type=Path, default=Path("models/yolo11n-cls.pt"))
    parser.add_argument("--output", type=Path, default=Path("models/accident-image-v1.pt"))
    parser.add_argument("--report-dir", type=Path, default=Path("data/image-training-v1"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seed", type=int, default=307895)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cuda:0 or cpu")
    parser.add_argument("--weak-dataset", type=Path, help="Grouped clip-level positive frames (one subfolder per video).")
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1 or args.image_size < 32 or args.image_size % 32:
        parser.error("Use positive epochs and threads, and an image size divisible by 32.")
    print(json.dumps(train(args.dataset, args.pretrained, args.output, args.report_dir, args.epochs, args.seed, args.threads, args.image_size, args.device, args.weak_dataset), indent=2))
