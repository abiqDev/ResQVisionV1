"""Fine-tune visual accident evidence using real frames and weak video bags."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from ultralytics import YOLO

from app.vision.image_evidence import ImageEvidenceClassifier, image_tensor
from training.prepare_video_refinement import RUN
from training.train_images import CLASSES, metrics, read_image, rows_for
from training.train_vehicle_focus import save_progress


START = Path("models/accident-image-incident-focus-gpu-v1.pt")
OUTPUT = Path("models/accident-image-video-refinement-v2.pt")
REPORT = RUN / "image"


def batch_images(paths, size, device, augment=False):
    batch = torch.stack([image_tensor(read_image(path), size) for path in paths]).to(device)
    if augment:
        if torch.rand(1).item() < 0.5:
            batch = batch.flip(-1)
        batch = (batch * (0.8 + 0.4 * torch.rand(1).item())).clamp_(0, 1)
    return batch


@torch.inference_mode()
def predict(model, rows, size, device):
    model.eval()
    results = []
    for start in range(0, len(rows), 16):
        paths = [path for path, _ in rows[start:start + 16]]
        probabilities, _ = model(batch_images(paths, size, device))
        results.extend(probabilities[:, 0].cpu().tolist())
    return np.asarray(results)


def evaluate(rows, probabilities, threshold):
    labels = np.asarray([label for _, label in rows])
    result = {"combined": metrics(probabilities, labels, threshold)}
    for source in ("video", "dataset3", "dataset4", "dataset4test"):
        mask = np.asarray([path.name.startswith(source + "_") for path, _ in rows])
        if mask.any() and len(set(labels[mask])) == 2:
            result[source] = metrics(probabilities[mask], labels[mask], threshold)
    return result


def calibrate(rows, probabilities):
    choices = []
    for threshold in np.arange(0.15, 0.86, 0.05):
        result = evaluate(rows, probabilities, float(threshold))
        score = 0.8 * result["video"]["balanced_accuracy"] + 0.2 * result["combined"]["balanced_accuracy"]
        choices.append((score, -abs(threshold - 0.5), float(threshold), result))
    score, _, threshold, result = max(choices, key=lambda item: item[:2])
    return score, threshold, result


def train(epochs=12, device="cuda:0"):
    report_path = REPORT / "metrics.json"
    if report_path.is_file():
        return json.loads(report_path.read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        raise RuntimeError("GPU training requires CUDA.")
    REPORT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(307895)
    torch.set_num_threads(4)
    classifier = YOLO(str(START), task="classify")
    model = classifier.model.to(device).float().eval()
    if tuple(model.names[index] for index in range(len(model.names))) != CLASSES:
        raise ValueError("Expected the ResQVision accident/normal class order.")
    size = int(classifier.ckpt.get("resqvision_image_size", 320))
    train_rows, val_rows, test_rows = [rows_for(RUN / "images", split) for split in ("train", "val", "test")]
    weak = [sorted(path.glob("*.jpg")) for path in sorted((RUN / "weak/train").iterdir()) if path.is_dir()]
    weak = [bag for bag in weak if bag]
    print(f"Image fine-tuning: {len(train_rows)} labeled frames, {len(weak)} weak accident clips, CUDA", flush=True)
    baseline_score, baseline_threshold, baseline_val = calibrate(val_rows, predict(model, val_rows, size, device))
    best_score, best_epoch, best_threshold = baseline_score, 0, baseline_threshold
    best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
    print(f"Baseline real-frame validation: {baseline_val['video']['balanced_accuracy']:.2%} balanced accuracy", flush=True)

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    layers = list(model.model)[-3:]
    for layer in layers:
        for parameter in layer.parameters():
            parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad],
                                  lr=0.00012, weight_decay=0.002)
    targets = torch.tensor([label for _, label in train_rows], dtype=torch.long)
    counts = targets.bincount(minlength=2).float()
    criterion = nn.CrossEntropyLoss(weight=(counts.sum() / (2 * counts)).to(device), label_smoothing=0.04)
    scaler = torch.amp.GradScaler("cuda")
    generator = torch.Generator().manual_seed(307895)
    progress = REPORT / "last-training.pt"
    history, start = [], 0
    if progress.is_file():
        state = torch.load(progress, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        generator.set_state(state["generator"])
        torch.set_rng_state(state["rng"])
        best_state, best_score, best_epoch, best_threshold = (state[key] for key in ("best_state", "best_score", "best_epoch", "best_threshold"))
        history, start = state["history"], state["epoch"]
        print(f"Resuming after epoch {start}", flush=True)

    for epoch in range(start, epochs):
        model.eval()
        for layer in layers:
            layer.train()
        losses = []
        for step, indices in enumerate(torch.randperm(len(train_rows), generator=generator).split(16), 1):
            if len(indices) < 2:
                continue
            inputs = batch_images([train_rows[index][0] for index in indices], size, device, augment=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda"):
                loss = criterion(model(inputs), targets[indices].to(device))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
            if step % 100 == 0:
                print(f"Scene epoch {epoch+1}/{epochs}, labeled batch {step}, loss {np.mean(losses):.4f}", flush=True)
        # Treat Dataset1's label as a clip label. Only require accident evidence
        # somewhere in that clip; pre-collision frames remain unlabeled.
        for indices in torch.randperm(len(weak), generator=generator).split(2):
            bags = [weak[index] for index in indices]
            inputs = batch_images([path for bag in bags for path in bag], size, device, augment=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda"):
                logits = model(inputs)
                margins = (logits[:, 0] - logits[:, 1]).split([len(bag) for bag in bags])
                loss = 0.2 * torch.stack([nn.functional.softplus(-margin.max()) for margin in margins]).mean()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        score, threshold, validation = calibrate(val_rows, predict(model, val_rows, size, device))
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "score": score, "threshold": threshold,
                        "validation": validation})
        if score > best_score:
            best_score, best_epoch, best_threshold = score, epoch + 1, threshold
            best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        save_progress(progress, {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                                 "generator": generator.get_state(), "rng": torch.get_rng_state(), "epoch": epoch + 1,
                                 "best_state": best_state, "best_score": best_score, "best_epoch": best_epoch,
                                 "best_threshold": best_threshold, "history": history})
        print(f"Scene epoch {epoch+1}/{epochs}: video accuracy {validation['video']['accuracy']:.2%}, "
              f"recall {validation['video']['recall']:.2%}, specificity {validation['video']['specificity']:.2%}", flush=True)
        if epoch + 1 - best_epoch >= 5:
            break

    model.load_state_dict(best_state)
    model.cpu().eval()
    classifier.ckpt["resqvision_image_size"] = size
    classifier.save(OUTPUT)
    exported = ImageEvidenceClassifier(OUTPUT, device)
    test = evaluate(test_rows, predict(exported.model, test_rows, size, device), best_threshold)
    baseline = ImageEvidenceClassifier(START, device)
    old_test = evaluate(test_rows, predict(baseline.model, test_rows, size, device), baseline_threshold)
    report = {"device": device, "model": str(OUTPUT), "training_frames": len(train_rows), "weak_training_clips": len(weak),
              "best_epoch": best_epoch, "threshold": best_threshold, "baseline_threshold": baseline_threshold,
              "validation_improved": best_epoch > 0, "baseline_validation": baseline_val, "baseline_test": old_test,
              "test": test, "history": history}
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"best_epoch": best_epoch, "baseline_test": old_test, "test": test}, indent=2), flush=True)
    return report


if __name__ == "__main__":
    train()
