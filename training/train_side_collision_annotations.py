"""Refine incident verification using manually timed Dataset1 collisions."""

import argparse
import itertools
import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from app.vision.incident_fusion import sha256
from training.__main__ import load_clips
from training.train_annotated_incidents import (ANNOTATIONS, BASE_MANIFEST, MOTION_CACHE, VISUAL_CACHE,
                                               diagnostics, fit_head, predictions, prepare_annotations, read_rows)
from training.train_incident_fusion import collect, score_set


RUN = Path("data/incident-side-collision-v2")
FINAL = Path("models/incident-fusion-side-collision-v2.pt")
CONFIGURATIONS = {
    "real_visual": (Path("models/incident-fusion-manual-calibrated-v1.pt"), VISUAL_CACHE),
    "dataset3_visual": (Path("models/incident-fusion-dataset3-focus-v1.pt"), Path("data/dataset3-focus-v1/fusion/visual-cache")),
}


def policy_rank(result):
    precision, recall = result["precision"] or 0.0, result["recall"] or 0.0
    coverage = result["accident_clips_with_candidate_near_label"] / max(1, result["accident_clips"])
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    false_budget = result["false_positive_rate"] <= 0.05
    return (false_budget and coverage >= 0.9, false_budget, coverage >= 0.9, f1, recall, precision)


def calibrate_heads(items, base_candidate, previous, tuned):
    """Choose head weights and thresholds using the original validation set only."""
    baseline = predictions(previous, items)
    updated = predictions(tuned, items)
    choices = {"previous": baseline, "fine_tuned": updated}
    best_policy = previous["policy"]
    best_sources = ("previous", "previous")
    best_score = score_set(items, *baseline, base_candidate, best_policy)
    best_rank = policy_rank(best_score)
    checked = 1
    positives = [(index, item.clip.accident, item.clip.times) for index, item in enumerate(items) if item.clip.accident is not None]
    for candidate_source, (first, _) in choices.items():
        for candidate_threshold in (0.15, 0.25, 0.35, 0.4, 0.5, 0.6, 0.7):
            coverage = sum(np.any((first[index] >= candidate_threshold) & (np.abs(times - impact) <= 1.0))
                           for index, impact, times in positives) / len(positives)
            if coverage < 0.9:
                continue
            for verifier_source, (_, second) in choices.items():
                for threshold, cooldown, quiet in itertools.product((0.45, 0.55, 0.65, 0.75, 0.85, 0.9, 0.95), (8.0, 12.0), (3, 5)):
                    policy = {"thresholds": (candidate_threshold, threshold), "cooldown_seconds": cooldown, "quiet_reset_steps": quiet}
                    result = score_set(items, first, second, base_candidate, policy)
                    checked += 1
                    rank = policy_rank(result)
                    if rank > best_rank:
                        best_rank, best_score = rank, result
                        best_policy, best_sources = policy, (candidate_source, verifier_source)
    checkpoints = {"previous": previous, "fine_tuned": tuned}
    selected = {"evidence": previous["evidence"], "policy": best_policy,
                "candidate": checkpoints[best_sources[0]]["candidate"], "verifier": checkpoints[best_sources[1]]["verifier"]}
    return selected, best_sources, checked


def holdout_diagnostics(previous, selected, evidence, heldout):
    results = {}
    for split in ("validation", "test"):
        items = [replace(item, clip=replace(item.clip, accident=heldout[item.clip.path], weak_accident=False))
                 for item in evidence if item.clip.split == split and item.clip.path in heldout]
        results[split] = {"recordings": len(items), "previous": diagnostics(previous, items), "selected": diagnostics(selected, items)}
    return results


def train_branch(name, checkpoint_path, visual_cache, clips, annotated, heldout, epochs, run=RUN,
                 include_annotated_validation=False, balance_annotations=False):
    folder = run / name
    folder.mkdir(parents=True, exist_ok=True)
    model_path = folder / "best.pt"
    report_path = folder / "metrics.json"
    if report_path.is_file() and model_path.is_file():
        return json.loads(report_path.read_text(encoding="utf-8"))
    print(f"\nTraining on {name} visual evidence: {checkpoint_path}", flush=True)
    previous = torch.load(checkpoint_path, weights_only=True, map_location="cpu")
    paths = {key: Path(item["path"]) for key, item in previous["evidence"].items()}
    for key, path in paths.items():
        if sha256(path) != previous["evidence"][key]["sha256"]:
            raise ValueError(f"Checkpoint mismatch for {key}")
    evidence, candidate, _, _ = collect(clips, paths, visual_cache, "cuda:0")
    manual = [item for item in evidence if item.clip.path in annotated and not item.clip.weak_accident]
    replay = [item for item in evidence if item.clip.split == "train" and item.clip.path not in annotated]
    parts = {split: [item for item in evidence if item.clip.split == split and not item.clip.weak_accident]
             for split in ("validation", "test")}
    if not manual or any(not part for part in parts.values()):
        raise ValueError("The annotated training or independent evaluation recordings are missing.")
    validation = list(parts["validation"])
    if include_annotated_validation:
        validation.extend(replace(item, clip=replace(item.clip, accident=heldout[item.clip.path], weak_accident=False))
                          for item in evidence if item.clip.split == "validation" and item.clip.weak_accident and item.clip.path in heldout)
    torch.manual_seed(307895)
    categories = {path: item["category"] for path, item in annotated.items()} if balance_annotations else None
    tuned = {"evidence": previous["evidence"]}
    report = {"source_model": str(checkpoint_path), "used_training_clips": len(manual), "heads": {}, "splits": {}}
    for head in ("candidate", "verifier"):
        tuned[head], history, best_epoch, examples = fit_head(previous[head], replay, manual, validation, head, "cuda:0", epochs,
                                                              manual_interval=8, manual_weight=0.2, category_by_path=categories)
        report["heads"][head] = {"best_epoch": best_epoch, "history": history, "manual_examples": examples}
    selected, sources, checked = calibrate_heads(validation, candidate, previous, tuned)
    report.update({"policy": selected["policy"], "candidate_source": sources[0], "verifier_source": sources[1], "policies_checked": checked})
    for split, items in parts.items():
        report["splits"][split] = {"previous": score_set(items, *predictions(previous, items), candidate, previous["policy"]),
                                  "selected": score_set(items, *predictions(selected, items), candidate, selected["policy"])}
    report["selection_validation"] = score_set(validation, *predictions(selected, validation), candidate, selected["policy"])
    report["additional_validation_clips"] = len(validation) - len(parts["validation"])
    report["side_collision_holdout"] = holdout_diagnostics(previous, selected, evidence, heldout)
    report["checkpoint"] = str(model_path)
    temporary = model_path.with_suffix(".tmp")
    torch.save(selected, temporary)
    temporary.replace(model_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"configuration": name, "heads": sources, "policy": selected["policy"], "splits": report["splits"]}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=FINAL)
    parser.add_argument("--previous-run", type=Path, help="Warm-start each visual configuration from an earlier annotation experiment.")
    parser.add_argument("--include-annotated-validation", action="store_true")
    parser.add_argument("--balance-annotations", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment.")
    if (args.run / "metrics.json").is_file():
        raise FileExistsError("This annotation refinement is already completed.")
    torch.set_num_threads(4)
    args.run.mkdir(parents=True, exist_ok=True)
    manifest = args.run / "manifest.csv"
    snapshot = args.run / "annotations.csv"
    if not snapshot.is_file():
        shutil.copyfile(ANNOTATIONS, snapshot)
    annotated, skipped = prepare_annotations(snapshot, manifest)
    original = {Path(row["path"]).resolve(): row for row in read_rows(BASE_MANIFEST)}
    heldout = {Path(row["path"]).resolve(): float(row["accident_seconds"]) for row in read_rows(snapshot)
               if row["accident_seconds"].strip() and original.get(Path(row["path"]).resolve(), {}).get("split") in ("validation", "test")}
    configurations = {name: (args.previous_run / name / "best.pt" if args.previous_run else model, cache)
                      for name, (model, cache) in CONFIGURATIONS.items()}
    first = torch.load(configurations["real_visual"][0], weights_only=True, map_location="cpu")
    for path, _ in configurations.values():
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        if checkpoint["evidence"]["detector"] != first["evidence"]["detector"]:
            raise ValueError("The visual configurations require different motion feature caches.")
    detector = Path(first["evidence"]["detector"]["path"])
    print(f"GPU: {torch.cuda.get_device_name(0)}, {len(annotated)} timed training videos, {len(heldout)} separately timed holdout videos", flush=True)
    clips = load_clips(manifest, detector, 1280, MOTION_CACHE, "cuda:0", True, True)
    reports = {}
    for name, (checkpoint, cache) in configurations.items():
        reports[name] = train_branch(name, checkpoint, cache, clips, annotated, heldout, args.epochs, args.run,
                                     args.include_annotated_validation, args.balance_annotations)
        torch.cuda.empty_cache()
    winner = max(reports, key=lambda name: policy_rank(reports[name].get("selection_validation", reports[name]["splits"]["validation"]["selected"])))
    final = reports[winner]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    shutil.copyfile(final["checkpoint"], temporary)
    temporary.replace(args.output)
    summary = {"annotations_sha256": sha256(snapshot), "timed_training_labels": len(annotated), "timed_holdout_labels": len(heldout),
               "excluded_from_training": skipped, "selected_configuration": winner, "checkpoint": str(args.output),
               "configurations": {key: {"splits": value["splits"], "heads": [value["candidate_source"], value["verifier_source"]],
                                        "policy": value["policy"], "annotated_holdout": value["side_collision_holdout"],
                                        "selection_validation": value.get("selection_validation", value["splits"]["validation"]["selected"]),
                                        "additional_validation_clips": value.get("additional_validation_clips", 0)}
                                  for key, value in reports.items()}}
    (args.run / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"selected_configuration": winner, "test": final["splits"]["test"], "holdout": final["side_collision_holdout"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
