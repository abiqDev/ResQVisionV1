"""Validate improvement options using saved features and independent crop splits."""

import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from app.vision.incident_fusion import FusionHead, build_fusion_features, fusion_probabilities, sha256
from app.vision.learned import AccidentClassifier, SAMPLE_FPS, WINDOW_STEPS, predict_windows
from app.vision.learned_verification import IncidentVerifier, confirmation_features, confirm_events, predict_confirmation
from app.vision.vehicle_types import VEHICLE_TYPES, VehicleTypeClassifier
from evaluation.metrics import score_clip, summarize
from training.train_images import read_image
from training.train_vehicle_focus import by_source, selection_score
from training.train_vehicles import rows_for


@dataclass
class Scores:
    path: Path
    split: str
    accident: float | None
    times: np.ndarray
    candidate: np.ndarray
    confirmation: np.ndarray


def cached_scores():
    fusion_path = Path("models/incident-fusion-incident-focus-gpu-v1.pt")
    checkpoint = torch.load(fusion_path, map_location="cpu", weights_only=True)
    paths = {key: Path(value["path"]) for key, value in checkpoint["evidence"].items()}
    hashes = {key: sha256(path) for key, path in paths.items()}
    candidate = torch.load(paths["motion_candidate"], map_location="cpu", weights_only=True)
    verifier = torch.load(paths["motion_verifier"], map_location="cpu", weights_only=True)
    first = AccidentClassifier()
    first.load_state_dict(candidate["model"])
    second = IncidentVerifier()
    second.load_state_dict(verifier["model"])
    heads = {}
    for name in ("candidate", "verifier"):
        parameters = checkpoint[name]
        head = FusionHead(len(parameters["mean"]))
        head.load_state_dict(parameters["model"])
        heads[name] = head
    motion_cache = Path("data/focused-real-gpu-v1/full-detail-features")
    visual_cache = Path("data/incident-focus-gpu-v1/fusion/visual-cache")
    result = {"validation": [], "test": []}
    skipped = []
    with Path("data/focused-real-manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] in result and row["label"] != "weak_accident"]
    for row in rows:
        path = Path(row["path"]).resolve(strict=True)
        accident = float(row["accident_seconds"]) if row["label"] == "accident" else None
        stat = path.stat()
        identity = (str(path), stat.st_size, stat.st_mtime_ns, hashes["detector"], candidate["tracking_image_size"], SAMPLE_FPS, WINDOW_STEPS, "detail-presentation-timestamp")
        key = hashlib.sha256(repr(identity).encode()).hexdigest()
        target = motion_cache / f"{key}.npz"
        if not target.is_file():
            skipped.append(str(path))
            continue
        with np.load(target, allow_pickle=False) as data:
            times, windows = data["times"], data["windows"]
        if accident is not None and times[-1] < accident:
            continue
        identity = (str(path), stat.st_size, stat.st_mtime_ns, hashes["image"], hashes["regions"], times.tobytes())
        target = visual_cache / (hashlib.sha256(repr(identity).encode()).hexdigest() + ".npz")
        if not target.is_file():
            skipped.append(str(path))
            continue
        with np.load(target, allow_pickle=False) as data:
            visual = data["windows"]
        motion = predict_windows(first, windows, candidate["mean"], candidate["scale"])
        follow = predict_confirmation(second, confirmation_features(windows), verifier["mean"], verifier["scale"])
        x, z = build_fusion_features(windows, motion, follow, visual)
        predictions = [fusion_probabilities(heads[name], features, checkpoint[name]["mean"], checkpoint[name]["scale"])
                       for name, features in (("candidate", x), ("verifier", z))]
        result[row["split"]].append(Scores(path, row["split"], accident, times, *predictions))
    print(f"Cached incident audit: {len(result['validation'])} validation, {len(result['test'])} test recordings", flush=True)
    return result, checkpoint["policy"], skipped


def joint_scores(item, alpha):
    if alpha == 0:
        return item.confirmation
    first = np.clip(item.candidate[:len(item.confirmation)], 1e-6, 1)
    second = np.clip(item.confirmation, 1e-6, 1)
    return np.exp(alpha * np.log(first) + (1 - alpha) * np.log(second))


def events_for(item, policy, joint=None):
    return confirm_events(item.times, item.candidate,
        joint_scores(item, policy.get("joint_alpha", 0)) if joint is None else joint,
        *policy["thresholds"], cooldown_seconds=policy["cooldown_seconds"], quiet_reset_steps=policy["quiet_reset_steps"])


def evaluate(items, policy, joints=None):
    return summarize([score_clip(item.accident, item.times[item.candidate >= policy["thresholds"][0]],
                                events_for(item, policy, joints[index] if joints is not None else None), 1.0)
                      for index, item in enumerate(items)])


def timing_audit(items, policy):
    counts = Counter()
    offsets = []
    for item in items:
        events = events_for(item, policy)
        if item.accident is None:
            counts["normal_recordings"] += 1
            counts["normal_alerts"] += len(events)
            continue
        counts["accident_recordings"] += 1
        counts["accident_recording_alerts"] += len(events)
        if not events:
            counts["no_alert"] += 1
            continue
        offset = min((event.contact_time - item.accident for event in events), key=abs)
        offsets.append(offset)
        if abs(offset) <= 1:
            counts["matched_within_one_second"] += 1
        else:
            counts["alert_at_wrong_time"] += 1
        counts["additional_alerts"] += max(0, len(events) - 1)
    return {**dict(counts), "nearest_alert_offset_median_seconds": float(np.median(offsets)) if offsets else None,
            "matches_by_tolerance_seconds": {str(tolerance): sum(abs(offset) <= tolerance for offset in offsets)
                                             for tolerance in (1, 2, 3, 5)}}


def event_f1(result):
    p, r = result["precision"] or 0.0, result["recall"] or 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def audit_incident(output):
    parts, baseline_policy, skipped = cached_scores()
    validation, test = parts["validation"], parts["test"]
    baseline = evaluate(validation, baseline_policy)
    choices = []
    for alpha in (0.0, 0.35, 0.7):
        joints = [joint_scores(item, alpha) for item in validation]
        for candidate, confirmation, cooldown, quiet in itertools.product((0.25, 0.45, 0.6, 0.7),
                (0.45, 0.6, 0.75, 0.85, 0.95), (4.0, 8.0, 12.0), (3, 5)):
            policy = {"joint_alpha": alpha, "thresholds": (candidate, confirmation), "cooldown_seconds": cooldown, "quiet_reset_steps": quiet}
            score = evaluate(validation, policy, joints)
            choices.append((event_f1(score), score, policy))
    def best_under(budget):
        possible = [item for item in choices if item[1]["false_positive_rate"] <= budget]
        return max(possible, key=lambda item: (item[0], item[1]["recall"], item[1]["precision"] or 0.0)) if possible else None
    report = {"baseline_policy": baseline_policy, "baseline": {"validation": baseline, "test": evaluate(test, baseline_policy)},
              "timing": {"validation": timing_audit(validation, baseline_policy), "test": timing_audit(test, baseline_policy)},
              "candidate_recall_on_validation": {str(threshold): sum(any(abs(time - item.accident) <= 1 for time in item.times[item.candidate >= threshold])
                   for item in validation if item.accident is not None) / sum(item.accident is not None for item in validation)
                   for threshold in (0.1, 0.25, 0.4, 0.55, 0.7, 0.85)}, "skipped_cached_recordings": skipped}
    for name, budget in (("best_balanced_policy", baseline["false_positive_rate"]), ("target_false_alert_policy", 0.05)):
        best = best_under(budget)
        if best is not None:
            _, score, policy = best
            report[name] = {"policy": policy, "validation": score, "test": evaluate(test, policy)}
    (output / "incident-policy-audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "skipped_cached_recordings"}, indent=2), flush=True)


def audit_vehicles(output, device):
    dataset = Path("data/vehicle-focus-corpus-v1")
    validation, test = [rows_for(dataset, split) for split in ("val", "test")]
    paths = [Path("models/vehicle-types-v2.pt"), Path("models/vehicle-types-focused-real-gpu-v1.pt"), Path("models/vehicle-types-car-truck-v1.pt")]

    def predict(model, rows):
        return np.concatenate([model.predict([read_image(path) for path, _ in rows[start:start + 32]]) for start in range(0, len(rows), 32)])

    val_scores, test_scores = [], []
    for path in paths:
        classifier = VehicleTypeClassifier(path, device=device)
        val_scores.append(predict(classifier, validation))
        test_scores.append(predict(classifier, test))
    val_scores, test_scores = np.asarray(val_scores), np.asarray(test_scores)
    mixtures = [np.asarray([a, b, 4 - a - b], dtype=np.float32) / 4 for a in range(5) for b in range(5 - a)]
    focus = (VEHICLE_TYPES.index("car"), VEHICLE_TYPES.index("truck"))

    def combine(scores, target, other):
        weights = np.repeat(other[:, None], len(VEHICLE_TYPES), axis=1)
        weights[:, focus] = target[:, None]
        result = (scores * weights[:, None, :]).sum(axis=0)
        return result / result.sum(axis=1, keepdims=True)

    candidates = []
    for target, other in itertools.product(mixtures, repeat=2):
        probabilities = combine(val_scores, target, other)
        results = by_source(validation, probabilities)
        candidates.append((selection_score(results), target, other, results))
    _, target, other, val_result = max(candidates, key=lambda item: item[0])
    report = {"models": [str(path) for path in paths], "car_truck_weights": target.tolist(), "other_weights": other.tolist(),
              "baseline": {"validation": by_source(validation, val_scores[-1]), "test": by_source(test, test_scores[-1])},
              "ensemble": {"validation": val_result, "test": by_source(test, combine(test_scores, target, other))}}
    (output / "vehicle-ensemble-audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Vehicle validation-selected weights: car/truck {target}, other classes {other}", flush=True)
    for name in ("baseline", "ensemble"):
        result = report[name]["test"]["combined"]
        print(f"{name}: {result['accuracy']:.1%} overall, car {result['per_class']['car']['recall']:.1%}, truck {result['per_class']['truck']['recall']:.1%}", flush=True)


def audit_detection(output):
    counts = {}
    classes = ("person", "car", "truck", "bus", "motorcycle", "bicycle", "van")
    for split in ("train", "val", "test"):
        values = Counter(int(line.split()[0]) for path in (Path("data/synthetic-detector-v1/labels") / split).glob("*.txt")
                         for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        counts[split] = {name: values[index] for index, name in enumerate(classes)}
    (output / "road-user-label-audit.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/target-accuracy-audit"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    audit_vehicles(args.output, args.device)
    audit_detection(args.output)
    audit_incident(args.output)
