"""Train a verifier that can learn from impacts near the beginning of a recording."""

import argparse
import hashlib
import json
from dataclasses import replace
from math import floor
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from app.vision.detail_prediction import pad_motion_history
from app.vision.frame_clock import FrameClock
from app.vision.image_evidence import ImageEvidenceClassifier
from app.vision.incident_fusion import build_fusion_features, sha256, visual_scores
from app.vision.learned import AccidentClassifier, SAMPLE_FPS, WINDOW_STEPS, predict_windows
from app.vision.learned_verification import IncidentVerifier, confirmation_features, predict_confirmation
from training.__main__ import load_clips, save_feature_cache
from training.train_annotated_incidents import BASE_MANIFEST, MOTION_CACHE, fit_head, predictions, read_rows
from training.train_incident_fusion import collect, score_set
from training.train_side_collision_annotations import CONFIGURATIONS, calibrate_heads, holdout_diagnostics, policy_rank


RUN = Path("data/incident-early-history-v1")
OUTPUT = Path("models/incident-fusion-early-history-v1.pt")


def initial_times(video, expected_full_time):
    """Recover the exact first sample timestamps from the same presentation clock."""
    capture = cv2.VideoCapture(str(video))
    times = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not np.isfinite(fps) or fps < SAMPLE_FPS:
            raise ValueError(f"Invalid video frame rate: {video}")
        clock = FrameClock(fps)
        next_sample = 0.0
        while len(times) < WINDOW_STEPS:
            ok, _ = capture.read()
            if not ok:
                break
            seconds = clock.time(capture.get(cv2.CAP_PROP_POS_MSEC))
            if seconds + 1e-9 < next_sample:
                continue
            next_sample = (floor((seconds + 1e-9) * SAMPLE_FPS) + 1) / SAMPLE_FPS
            times.append(seconds)
    finally:
        capture.release()
    if len(times) != WINDOW_STEPS or not np.isclose(times[-1], expected_full_time, atol=1e-6, rtol=0):
        raise ValueError(f"Initial samples do not match the cached video timeline: {video}")
    return np.asarray(times[:-1])


def expand_evidence(items, paths, hashes, candidate, verifier, cache):
    """Reuse completed motion and visual windows; compute only the missing prefix."""
    cache.mkdir(parents=True, exist_ok=True)
    first, second = AccidentClassifier(), IncidentVerifier()
    first.load_state_dict(candidate["model"])
    second.load_state_dict(verifier["model"])
    classifier = ImageEvidenceClassifier(paths["image"], "cuda:0")
    regions = YOLO(str(paths["regions"]))
    result = []
    for index, item in enumerate(items, 1):
        clip = item.clip
        stat = clip.path.stat()
        identity = (str(clip.path), stat.st_size, stat.st_mtime_ns, hashes["image"], hashes["regions"],
                    float(clip.times[0]), "partial-history-v1")
        target = cache / (hashlib.sha256(repr(identity).encode()).hexdigest() + ".npz")
        if target.is_file():
            with np.load(target, allow_pickle=False) as data:
                prefix_times, prefix_visual = data["times"], data["windows"]
        else:
            prefix_times = initial_times(clip.path, clip.times[0])
            prefix_visual = visual_scores(clip.path, prefix_times, classifier, regions, "cuda:0", batch_size=WINDOW_STEPS - 1)
            save_feature_cache(target, prefix_times, prefix_visual)
        if len(prefix_times) != WINDOW_STEPS - 1 or prefix_visual.shape != (WINDOW_STEPS - 1, 2):
            raise ValueError(f"Invalid initial visual cache: {target}")
        prefix_windows = np.stack([pad_motion_history(clip.windows[0, :count]) for count in range(1, WINDOW_STEPS)])
        times = np.concatenate((prefix_times, clip.times))
        windows = np.concatenate((prefix_windows, clip.windows))
        visual = np.concatenate((prefix_visual, item.visual))
        expanded = replace(clip, times=times, windows=windows, weak_accident=clip.weak_accident and clip.accident is None)
        motion = predict_windows(first, windows, candidate["mean"], candidate["scale"])
        confirmation = predict_confirmation(second, confirmation_features(windows), verifier["mean"], verifier["scale"])
        x, z = build_fusion_features(windows, motion, confirmation, visual)
        result.append(replace(item, clip=expanded, candidate=x, verifier=z, motion=motion, confirmation=confirmation, visual=visual))
        if index % 25 == 0 or index == len(items):
            print(f"Early history [{index}/{len(items)}]: cached first {WINDOW_STEPS-1} samples", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-run", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--prefix-cache", type=Path)
    parser.add_argument("--source", choices=tuple(CONFIGURATIONS), help="Visual configuration to use for partial history.")
    parser.add_argument("--warm-start", type=Path, help="Previously trained partial-history checkpoint with matching evidence.")
    parser.add_argument("--balance-annotations", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment.")
    if (args.run / "metrics.json").is_file():
        raise FileExistsError("Early-history verification training is already complete.")
    torch.set_num_threads(4)
    torch.manual_seed(307895)
    args.run.mkdir(parents=True, exist_ok=True)
    prior_report = json.loads((args.previous_run / "metrics.json").read_text(encoding="utf-8"))
    source = args.source or prior_report["selected_configuration"]
    reference_path = args.previous_run / source / "best.pt"
    previous_path = args.warm_start or reference_path
    previous = torch.load(previous_path, weights_only=True, map_location="cpu")
    if args.warm_start:
        reference = torch.load(reference_path, weights_only=True, map_location="cpu")
        if not previous.get("include_partial_history") or previous["evidence"] != reference["evidence"]:
            raise ValueError("The partial-history warm-start checkpoint must match the requested visual evidence.")
    paths = {name: Path(value["path"]) for name, value in previous["evidence"].items()}
    for name, path in paths.items():
        if sha256(path) != previous["evidence"][name]["sha256"]:
            raise ValueError(f"Checkpoint mismatch for {name}")
    manifest = args.previous_run / "manifest.csv"
    original = {Path(row["path"]).resolve(): row for row in read_rows(BASE_MANIFEST)}
    annotated = {Path(row["path"]).resolve(): row["category"] for row in read_rows(manifest) if row["split"] == "train" and row["label"] == "accident"
                 and original[Path(row["path"]).resolve()]["label"] == "weak_accident"}
    heldout = {Path(row["path"]).resolve(): float(row["accident_seconds"]) for row in read_rows(args.previous_run / "annotations.csv")
               if row["accident_seconds"].strip() and original.get(Path(row["path"]).resolve(), {}).get("split") in ("validation", "test")}
    print(f"Expanding temporal history for {len(annotated)} annotated training clips using {source} evidence.", flush=True)
    clips = load_clips(manifest, paths["detector"], 1280, MOTION_CACHE, "cuda:0", True, True)
    items, candidate, verifier, hashes = collect(clips, paths, CONFIGURATIONS[source][1], "cuda:0")
    evidence = expand_evidence(items, paths, hashes, candidate, verifier, args.prefix_cache or args.run / "prefix-cache")
    del items
    manual = [item for item in evidence if item.clip.path in annotated and not item.clip.weak_accident]
    replay = [item for item in evidence if item.clip.split == "train" and item.clip.path not in annotated]
    parts = {split: [item for item in evidence if item.clip.split == split and not item.clip.weak_accident]
             for split in ("validation", "test")}
    validation = list(parts["validation"])
    validation.extend(replace(item, clip=replace(item.clip, accident=heldout[item.clip.path], weak_accident=False))
                      for item in evidence if item.clip.split == "validation" and item.clip.weak_accident and item.clip.path in heldout)
    tuned = {"evidence": previous["evidence"]}
    report = {"source_model": str(previous_path), "used_training_clips": len(manual), "heads": {}, "splits": {}}
    for name in ("candidate", "verifier"):
        tuned[name], history, epoch, examples = fit_head(previous[name], replay, manual, validation, name, "cuda:0", args.epochs,
                                                        manual_interval=8, manual_weight=0.2,
                                                        category_by_path=annotated if args.balance_annotations else None)
        report["heads"][name] = {"best_epoch": epoch, "history": history, "manual_examples": examples}
    selected, sources, checked = calibrate_heads(validation, candidate, previous, tuned)
    selected["include_partial_history"] = True
    selection = score_set(validation, *predictions(selected, validation), candidate, selected["policy"])
    prior_selection = prior_report["configurations"][source]["selection_validation"]
    report.update({"policy": selected["policy"], "heads_selected": sources, "policies_checked": checked,
                   "selection_validation": selection, "previous_selection_validation": prior_selection,
                   "validation_improved": policy_rank(selection) > policy_rank(prior_selection)})
    for split, part in parts.items():
        report["splits"][split] = {"previous": prior_report["configurations"][source]["splits"][split]["selected"],
                                 "partial_history": score_set(part, *predictions(selected, part), candidate, selected["policy"])}
        if args.warm_start:
            report["splits"][split]["warm_start"] = score_set(part, *predictions(previous, part), candidate, previous["policy"])
    report["annotated_holdout"] = holdout_diagnostics(previous, selected, evidence, heldout)
    for split, result in report["annotated_holdout"].items():
        result["previous"] = prior_report["configurations"][source]["annotated_holdout"][split]["selected"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report["checkpoint"] = str(args.output)
    temporary = args.output.with_suffix(".tmp")
    torch.save(selected, temporary)
    temporary.replace(args.output)
    (args.run / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"validation_improved": report["validation_improved"], "splits": report["splits"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
