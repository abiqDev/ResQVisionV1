"""Learn incident decisions from new visual evidence and cached real-video motion."""

import argparse
import hashlib
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from ultralytics import YOLO

from app.vision.image_evidence import ImageEvidenceClassifier
from app.vision.incident_fusion import FusionHead, build_fusion_features, fusion_probabilities, sha256, visual_scores
from app.vision.learned import AccidentClassifier, predict_windows
from app.vision.learned_verification import IncidentVerifier, confirmation_features, confirm_events, predict_confirmation
from training.__main__ import Clip, load_clips, save_feature_cache
from training.verify import evaluate_method


ROOT = Path(__file__).resolve().parents[1]
DETECTOR = Path("data/focused-real-gpu-v1/detector/weights/best.pt")
MOTION_CANDIDATE = Path("models/accident-detail-event-full-focused-real-gpu-v1.pt")
MOTION_VERIFIER = Path("models/accident-detail-verifier-full-focused-real-gpu-v1.pt")


@dataclass
class EvidenceClip:
    clip: Clip
    candidate: np.ndarray
    verifier: np.ndarray
    motion: np.ndarray
    confirmation: np.ndarray
    visual: np.ndarray


def collect(clips, paths, cache, device):
    cache.mkdir(parents=True, exist_ok=True)
    hashes = {name: sha256(path) for name, path in paths.items()}
    candidate = torch.load(paths["motion_candidate"], weights_only=True, map_location="cpu")
    verifier = torch.load(paths["motion_verifier"], weights_only=True, map_location="cpu")
    if candidate["detector_sha256"] != hashes["detector"] or verifier["candidate_sha256"] != hashes["motion_candidate"]:
        raise ValueError("The motion checkpoints are incompatible with the detailed tracking detector.")
    first = AccidentClassifier()
    first.load_state_dict(candidate["model"])
    second = IncidentVerifier()
    second.load_state_dict(verifier["model"])
    classifier = ImageEvidenceClassifier(paths["image"], device)
    region_detector = YOLO(str(paths["regions"]))
    evidence, failures = [], []
    for index, clip in enumerate(clips, 1):
        stat = clip.path.stat()
        identity = (str(clip.path), stat.st_size, stat.st_mtime_ns, hashes["image"], hashes["regions"], clip.times.tobytes())
        target = cache / (hashlib.sha256(repr(identity).encode()).hexdigest() + ".npz")
        try:
            if target.is_file():
                with np.load(target, allow_pickle=False) as data:
                    visual = data["windows"]
            else:
                visual = visual_scores(clip.path, clip.times, classifier, region_detector, device)
                save_feature_cache(target, clip.times, visual)
            motion = predict_windows(first, clip.windows, candidate["mean"], candidate["scale"])
            confirmation = predict_confirmation(second, confirmation_features(clip.windows), verifier["mean"], verifier["scale"])
            x, z = build_fusion_features(clip.windows, motion, confirmation, visual)
            evidence.append(EvidenceClip(clip, x, z, motion, confirmation, visual))
        except (ValueError, OSError) as error:
            failures.append({"path": str(clip.path), "reason": str(error)})
        if index % 10 == 0 or index == len(clips):
            print(f"Visual evidence [{index}/{len(clips)}]: {len(evidence)} ready, {len(failures)} skipped", flush=True)
    (cache / "failures.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    return evidence, candidate, verifier, hashes


def examples(items, name):
    features, labels, weights, weak = [], [], [], []
    for item in items:
        matrix = getattr(item, name)
        if not len(matrix):
            continue
        motion = item.motion[:len(matrix)]
        visual = item.visual[:len(matrix)]
        if item.clip.weak_accident:
            # The accident exists somewhere in these clips, but exact timing is
            # unavailable. Keep a bag of plausible contexts instead of inventing labels.
            top = np.argsort(motion + visual.max(axis=1))[-min(12, len(matrix)):]
            weak.append(matrix[top])
            continue
        times = item.clip.times[:len(matrix)]
        if item.clip.accident is None:
            positive = np.zeros(len(times), dtype=bool)
            negative = np.ones(len(times), dtype=bool)
        else:
            offset = times - item.clip.accident
            positive = np.abs(offset) <= 0.8
            # The time near the crash and the initial aftermath are ambiguous
            # for event onset supervision. Later windows contain no new labeled crash.
            negative = (offset <= -1.5) | (offset >= 4.0)
        use = positive | negative
        hard = negative & ((motion >= 0.5) | (visual.max(axis=1) >= 0.5))
        features.append(matrix[use])
        labels.append(positive[use].astype(np.float32))
        weights.append(np.where(hard[use], 1.75, 1.0).astype(np.float32))
    return np.concatenate(features), np.concatenate(labels), np.concatenate(weights), weak


def fit_head(train, validation, name, device, epochs=30):
    x, y, weights, weak = examples(train, name)
    val_x, val_y, _, _ = examples(validation, name)
    x, y, weights, val_x, val_y = [torch.as_tensor(value, dtype=torch.float32, device=device) for value in (x, y, weights, val_x, val_y)]
    if not 0 < y.sum() < len(y):
        raise ValueError(f"The {name} fusion head requires positive and negative labels.")
    mean, scale = x.mean(0), x.std(0).clamp_min(0.01)
    x, val_x = (x - mean) / scale, (val_x - mean) / scale
    weak = [(torch.as_tensor(bag, dtype=torch.float32, device=device) - mean) / scale for bag in weak]
    model = FusionHead(x.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
    positive_weight = weights[y == 0].sum() / weights[y == 1].sum()
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weight, reduction="none")
    history, best_loss, best_state = [], float("inf"), None
    print(f"Training {name}: {len(y)} labeled contexts, {int(y.sum())} positive contexts, {len(weak)} weak clips", flush=True)
    for epoch in range(epochs):
        model.train()
        for indices in torch.randperm(len(y)).split(256):
            optimizer.zero_grad()
            loss = (criterion(model(x[indices]).flatten(), y[indices]) * weights[indices]).mean()
            loss.backward()
            optimizer.step()
        for index in torch.randperm(len(weak)).tolist():
            optimizer.zero_grad()
            loss = 0.1 * nn.functional.softplus(-model(weak[index]).max())
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            # Balanced validation loss selects model weights independently of the final event policy.
            val_loss = float(criterion(model(val_x).flatten(), val_y).mean())
        history.append(val_loss)
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch == 0 or (epoch + 1) % 5 == 0:
            print(f"{name} epoch {epoch + 1}/{epochs}: validation loss {val_loss:.4f}", flush=True)
    model.load_state_dict(best_state)
    return model.cpu(), mean.cpu(), scale.cpu(), history


def score_set(part, first, second, base_candidate, policy):
    return evaluate_method([item.clip for item in part], first, second, base_candidate,
                           policy["thresholds"], cooldown_seconds=policy["cooldown_seconds"], quiet_reset_steps=policy["quiet_reset_steps"])[0]


def calibrate(part, first, second, base_candidate, baseline):
    choices = []
    for candidate, confirmation, cooldown, quiet in itertools.product((0.25, 0.4, 0.55, 0.7),
            (0.3, 0.45, 0.6, 0.75, 0.85, 0.95), (4.0, 8.0), (3, 5)):
        policy = {"thresholds": (candidate, confirmation), "cooldown_seconds": cooldown, "quiet_reset_steps": quiet}
        score = score_set(part, first, second, base_candidate, policy)
        precision, recall = score["precision"] or 0.0, score["recall"] or 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        within_budget = score["false_positive_rate"] <= baseline["false_positive_rate"]
        choices.append(((within_budget and recall >= baseline["recall"], within_budget, f1, recall, precision,
                         -score["unmatched_alerts"]), policy))
    return max(choices, key=lambda item: item[0])[1]


def train(image_weights: Path, region_weights: Path, report_dir: Path, output: Path, device: str,
          manifest: Path = Path("data/focused-real-manifest.csv")):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training run.")
    torch.manual_seed(307895)
    torch.set_num_threads(4)
    if (report_dir / "metrics.json").exists():
        raise FileExistsError("Fusion training has already completed.")
    report_dir.mkdir(parents=True, exist_ok=True)
    paths = {"image": image_weights, "regions": region_weights, "detector": DETECTOR,
             "motion_candidate": MOTION_CANDIDATE, "motion_verifier": MOTION_VERIFIER}
    clips = load_clips(manifest, DETECTOR, 1280,
                       Path("data/focused-real-gpu-v1/full-detail-features"), device, True, True)
    evidence, base_candidate, base_verifier, hashes = collect(clips, paths, report_dir / "visual-cache", device)
    train_items = [item for item in evidence if item.clip.split == "train"]
    parts = {split: [item for item in evidence if item.clip.split == split and not item.clip.weak_accident] for split in ("validation", "test")}
    if any(not part for part in parts.values()):
        raise ValueError("Independent validation and test recordings are required.")
    first, mean1, scale1, history1 = fit_head(train_items, parts["validation"], "candidate", device)
    second, mean2, scale2, history2 = fit_head(train_items, parts["validation"], "verifier", device)
    baseline_policy = {"thresholds": base_verifier["thresholds"], "cooldown_seconds": base_verifier["cooldown_seconds"],
                       "quiet_reset_steps": base_verifier["quiet_reset_steps"]}

    def predict(part):
        return ([fusion_probabilities(first, item.candidate, mean1, scale1) for item in part],
                [fusion_probabilities(second, item.verifier, mean2, scale2) for item in part])

    validation = parts["validation"]
    previous = score_set(validation, [item.motion for item in validation], [item.confirmation for item in validation], base_candidate, baseline_policy)
    val_first, val_second = predict(validation)
    policy = calibrate(validation, val_first, val_second, base_candidate, previous)
    report = {"device": device, "training_recordings": len(train_items), "policy": policy,
              "candidate_training_loss": history1, "verifier_training_loss": history2, "splits": {}}
    for split, part in parts.items():
        a, b = (val_first, val_second) if split == "validation" else predict(part)
        report["splits"][split] = {"motion_only": score_set(part, [item.motion for item in part], [item.confirmation for item in part], base_candidate, baseline_policy),
                                  "visual_motion_fusion": score_set(part, a, b, base_candidate, policy)}
        weak = [item for item in evidence if item.clip.split == split and item.clip.weak_accident]
        if weak:
            weak_first, weak_second = predict(weak)
            old_detected = sum(bool(confirm_events(item.clip.times, item.motion, item.confirmation,
                *baseline_policy["thresholds"], cooldown_seconds=baseline_policy["cooldown_seconds"],
                quiet_reset_steps=baseline_policy["quiet_reset_steps"])) for item in weak)
            new_detected = sum(bool(confirm_events(item.clip.times, a, b, *policy["thresholds"],
                cooldown_seconds=policy["cooldown_seconds"], quiet_reset_steps=policy["quiet_reset_steps"]))
                for item, a, b in zip(weak, weak_first, weak_second, strict=True))
            report["splits"][split]["weak_accident_recordings"] = len(weak)
            report["splits"][split]["weak_clip_detection_rates"] = {"motion_only": old_detected / len(weak), "visual_motion_fusion": new_detected / len(weak)}
    evidence_paths = {name: {"path": str(path.resolve().relative_to(ROOT)).replace("\\", "/"), "sha256": hashes[name]} for name, path in paths.items()}
    checkpoint = {"candidate": {"model": first.state_dict(), "mean": mean1, "scale": scale1},
                  "verifier": {"model": second.state_dict(), "mean": mean2, "scale": scale2}, "policy": policy, "evidence": evidence_paths}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(output)
    (report_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["splits"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--regions", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--manifest", type=Path, default=Path("data/focused-real-manifest.csv"))
    args = parser.parse_args()
    train(args.images, args.regions, args.report_dir, args.output, args.device, args.manifest)
