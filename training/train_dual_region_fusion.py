"""Continue Latest Model with both real-road and manually refined region evidence."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from app.review.models import LATEST_FUSION
from app.vision.incident_fusion import build_fusion_features, load_fusion_checkpoint, sha256
from training.__main__ import load_clips
from training.train_annotated_incidents import BASE_MANIFEST, MOTION_CACHE, fit_head, predictions, prepare_annotations, read_rows
from training.train_incident_fusion import collect, score_set
from training.train_side_collision_annotations import calibrate_heads, holdout_diagnostics, policy_rank


ROOT = Path(__file__).resolve().parents[1]
BASE_VISUAL_CACHE = Path("data/dataset3-focus-v1/fusion/visual-cache")
TIMED_ANNOTATIONS = Path("data/incident-mixed-annotations-v4/annotations.csv")


def expanded_columns(old_count, groups):
    """Keep the two original scene/region values in every visual feature group."""
    prefix = old_count - 2 * groups
    old_columns = list(range(prefix)) + [prefix + 3 * index + offset for index in range(groups) for offset in (0, 1)]
    added_columns = [prefix + 3 * index + 2 for index in range(groups)]
    return old_columns, added_columns


def extend_head(previous, additional, groups):
    """Warm-start an expanded fusion head with zero-weight auxiliary features."""
    old_count = len(previous["mean"])
    old_columns, added_columns = expanded_columns(old_count, groups)
    if additional.ndim != 2 or additional.shape[1] != groups or not len(additional):
        raise ValueError("Training statistics for all new region features are required.")
    mean = torch.zeros(old_count + groups, dtype=torch.float32)
    scale = torch.ones_like(mean)
    mean[old_columns], scale[old_columns] = previous["mean"], previous["scale"]
    samples = torch.as_tensor(additional, dtype=torch.float32)
    mean[added_columns], scale[added_columns] = samples.mean(0), samples.std(0, unbiased=False).clamp_min(0.01)
    state = dict(previous["model"])
    first = state["0.weight"]
    extended = first.new_zeros((len(first), old_count + groups))
    extended[:, old_columns] = first
    state["0.weight"] = extended
    return {"model": state, "mean": mean, "scale": scale}


def combined_evidence(primary, auxiliary):
    by_path = {item.clip.path: item for item in auxiliary}
    if set(by_path) != {item.clip.path for item in primary}:
        raise ValueError("The two region detectors did not produce evidence for the same recordings.")
    result = []
    for item in primary:
        other = by_path[item.clip.path]
        if not np.array_equal(item.clip.times, other.clip.times):
            raise ValueError(f"Region evidence timelines differ for {item.clip.path}")
        visual = np.column_stack((item.visual, other.visual[:, 1])).astype(np.float32)
        first, second = build_fusion_features(item.clip.windows, item.motion, item.confirmation, visual)
        result.append(replace(item, visual=visual, candidate=first, verifier=second))
    return result


def selection_validation(evidence, heldout):
    items = [item for item in evidence if item.clip.split == "validation" and not item.clip.weak_accident]
    items.extend(replace(item, clip=replace(item.clip, accident=heldout[item.clip.path], weak_accident=False))
                 for item in evidence if item.clip.split == "validation" and item.clip.weak_accident and item.clip.path in heldout)
    return items


def train_dual_region_fusion(latest, region_checkpoint, run, output, epochs=15, annotations=TIMED_ANNOTATIONS):
    report_path = run / "metrics.json"
    if report_path.is_file():
        return json.loads(report_path.read_text(encoding="utf-8"))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for dual-region fusion training.")
    torch.set_num_threads(4)
    torch.manual_seed(307895)
    run.mkdir(parents=True, exist_ok=True)
    manifest = run / "manifest.csv"
    annotated, _ = prepare_annotations(annotations, manifest)
    categories = {path: record["category"] for path, record in annotated.items()}
    original = {Path(row["path"]).resolve(): row for row in read_rows(BASE_MANIFEST)}
    heldout = {Path(row["path"]).resolve(): float(row["accident_seconds"]) for row in read_rows(annotations)
               if row["accident_seconds"].strip() and original.get(Path(row["path"]).resolve(), {}).get("split") in ("validation", "test")}
    paths = {name: ROOT / value["path"] for name, value in latest["evidence"].items()}
    if "auxiliary_regions" in paths:
        raise ValueError("This experiment expects a single-region Latest Model as its starting point.")
    clips = load_clips(manifest, paths["detector"], 1280, MOTION_CACHE, "cuda:0", True, True)
    primary, candidate, _, _ = collect(clips, paths, BASE_VISUAL_CACHE, "cuda:0")
    new_paths = dict(paths)
    new_paths["regions"] = region_checkpoint
    print("Extracting additional accident-region scores from the manual-label detector.", flush=True)
    auxiliary, _, _, _ = collect(clips, new_paths, run / "auxiliary-visual-cache", "cuda:0")
    evidence = combined_evidence(primary, auxiliary)
    del auxiliary
    old_validation = selection_validation(primary, heldout)
    validation = selection_validation(evidence, heldout)
    manual = [item for item in evidence if item.clip.path in annotated and not item.clip.weak_accident]
    replay = [item for item in evidence if item.clip.split == "train" and item.clip.path not in annotated]
    seed = {"evidence": dict(latest["evidence"]), "policy": latest["policy"]}
    seed["evidence"]["auxiliary_regions"] = {"path": region_checkpoint.resolve().relative_to(ROOT).as_posix(),
                                              "sha256": sha256(region_checkpoint)}
    for name, groups in (("candidate", 3), ("verifier", 5)):
        _, columns = expanded_columns(len(latest[name]["mean"]), groups)
        data = np.concatenate([getattr(item, name)[:, columns] for item in evidence
                               if item.clip.split == "train" and not item.clip.weak_accident and len(getattr(item, name))])
        seed[name] = extend_head(latest[name], data, groups)
    # The initial expanded model must reproduce the deployed Latest Model's
    # scores before the new feature weights are optimized.
    for original_scores, expanded_scores in zip(predictions(latest, old_validation[:10]), predictions(seed, validation[:10]), strict=True):
        for old, new in zip(original_scores, expanded_scores, strict=True):
            if not np.allclose(old, new, atol=1e-5, rtol=1e-5):
                raise ValueError("The expanded fusion head does not preserve the original predictions.")
    tuned = {"evidence": seed["evidence"]}
    report = {"source_model": str(ROOT / LATEST_FUSION), "auxiliary_region_checkpoint": str(region_checkpoint),
              "annotations_sha256": sha256(annotations),
              "matched_manual_training_clips": len(manual), "heads": {}, "splits": {}}
    for name in ("candidate", "verifier"):
        tuned[name], history, epoch, examples = fit_head(seed[name], replay, manual, validation, name, "cuda:0", epochs,
                                                         manual_interval=8, manual_weight=0.2, category_by_path=categories)
        report["heads"][name] = {"best_epoch": epoch, "history": history, "manual_examples": examples}
    selected, sources, checked = calibrate_heads(validation, candidate, seed, tuned)
    before = score_set(old_validation, *predictions(latest, old_validation), candidate, latest["policy"])
    after = score_set(validation, *predictions(selected, validation), candidate, selected["policy"])
    report.update({"policy": selected["policy"], "heads_selected": sources, "policies_checked": checked,
                   "validation_improved": policy_rank(after) > policy_rank(before), "baseline_selection_validation": before,
                   "selection_validation": after, "checkpoint": str(output)})
    for split in ("validation", "test"):
        old_items = [item for item in primary if item.clip.split == split and not item.clip.weak_accident]
        new_items = [item for item in evidence if item.clip.split == split and not item.clip.weak_accident]
        report["splits"][split] = {"latest_model": score_set(old_items, *predictions(latest, old_items), candidate, latest["policy"]),
                                  "dual_regions": score_set(new_items, *predictions(selected, new_items), candidate, selected["policy"])}
    report["annotated_holdout"] = holdout_diagnostics(seed, selected, evidence, heldout)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    torch.save(selected, temporary)
    temporary.replace(output)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"validation_improved": report["validation_improved"], "splits": report["splits"]}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regions", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--annotations", type=Path, default=TIMED_ANNOTATIONS)
    args = parser.parse_args()
    latest, _ = load_fusion_checkpoint(ROOT / LATEST_FUSION, ROOT)
    train_dual_region_fusion(latest, args.regions, args.run, args.output, args.epochs, args.annotations)


if __name__ == "__main__":
    main()
