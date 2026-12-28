"""Evaluate a combination of initial-history and complete-history incident models."""

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from app.vision.incident_fusion import sha256
from app.vision.learned_verification import confirm_events
from evaluation.metrics import score_clip, summarize
from training.__main__ import load_clips
from training.train_annotated_incidents import BASE_MANIFEST, MOTION_CACHE, predictions, read_rows
from training.train_early_incidents import expand_evidence
from training.train_incident_fusion import collect
from training.train_side_collision_annotations import CONFIGURATIONS, policy_rank


ANNOTATIONS = Path("data/incident-mixed-annotations-v4")
FULL = Path("models/incident-fusion-mixed-annotations-v4.pt")
EARLY = Path("models/incident-fusion-early-history-v2.pt")
REPORT = Path("data/incident-hybrid-v1/metrics.json")


@dataclass
class Recording:
    split: str
    accident: float | None
    manually_timed: bool
    full_times: np.ndarray
    full_candidates: np.ndarray
    full_events: list
    early_times: np.ndarray
    early_candidate: np.ndarray
    early_confirmation: np.ndarray


def baseline(recordings):
    return summarize([score_clip(item.accident, item.full_candidates, item.full_events, 1.0) for item in recordings])


def initial_predictions(recordings, thresholds, policy):
    candidate, confirmation = thresholds
    return [(item.early_times[item.early_candidate >= candidate],
             confirm_events(item.early_times, item.early_candidate, item.early_confirmation, candidate, confirmation,
                            cooldown_seconds=policy["cooldown_seconds"], quiet_reset_steps=policy["quiet_reset_steps"]))
            for item in recordings]


def combine(recordings, initial, extra_seconds, cooldown):
    scores = []
    for item, (candidate_times, events) in zip(recordings, initial, strict=True):
        cutoff = item.full_times[0] + extra_seconds
        candidates = np.concatenate((candidate_times[candidate_times < cutoff], item.full_candidates))
        combined = sorted([event for event in events if event.contact_time < cutoff] + item.full_events,
                          key=lambda event: event.contact_time)
        accepted = []
        for event in combined:
            if not accepted or event.contact_time >= accepted[-1].contact_time + cooldown:
                accepted.append(event)
        scores.append(score_clip(item.accident, candidates, accepted, 1.0))
    return summarize(scores)


def main():
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to load the visual evidence.")
    full, early = (torch.load(path, weights_only=True, map_location="cpu") for path in (FULL, EARLY))
    if full["evidence"] != early["evidence"] or not early.get("include_partial_history"):
        raise ValueError("The two models must use the same visual and motion checkpoint hashes.")
    paths = {name: Path(item["path"]) for name, item in full["evidence"].items()}
    if any(sha256(path) != full["evidence"][name]["sha256"] for name, path in paths.items()):
        raise ValueError("The original evidence checkpoint files changed.")
    original = {Path(row["path"]).resolve(): row for row in read_rows(BASE_MANIFEST)}
    manual = {Path(row["path"]).resolve(): float(row["accident_seconds"]) for row in read_rows(ANNOTATIONS / "annotations.csv")
              if row["accident_seconds"].strip() and original.get(Path(row["path"]).resolve(), {}).get("split") in ("validation", "test")}
    clips = load_clips(ANNOTATIONS / "manifest.csv", paths["detector"], 1280, MOTION_CACHE, "cuda:0", True, True)
    clips = [clip for clip in clips if clip.split in ("validation", "test") and (not clip.weak_accident or clip.path in manual)]
    items, candidate, verifier, hashes = collect(clips, paths, CONFIGURATIONS["dataset3_visual"][1], "cuda:0")
    expanded = expand_evidence(items, paths, hashes, candidate, verifier, Path("data/incident-early-history-v1/prefix-cache"))
    full_candidate, full_confirmation = predictions(full, items)
    early_candidate, early_confirmation = predictions(early, expanded)
    full_policy = full["policy"]
    recordings = []
    for item, prefix, first, second, initial_first, initial_second in zip(items, expanded, full_candidate, full_confirmation, early_candidate, early_confirmation, strict=True):
        clip = item.clip
        is_manual = clip.weak_accident and clip.path in manual
        events = confirm_events(clip.times, first, second, *full_policy["thresholds"],
                                cooldown_seconds=full_policy["cooldown_seconds"], quiet_reset_steps=full_policy["quiet_reset_steps"])
        recordings.append(Recording(clip.split, manual[clip.path] if is_manual else clip.accident, is_manual,
                                    clip.times, clip.times[first >= full_policy["thresholds"][0]], events,
                                    prefix.clip.times, initial_first, initial_second))
    validation = [item for item in recordings if item.split == "validation"]
    selected = None
    rank = policy_rank(baseline(validation))
    count = 0
    for thresholds in itertools.product((0.25, 0.35, 0.45, 0.55, 0.65), (0.65, 0.75, 0.85, 0.9, 0.95, 0.97)):
        initial = initial_predictions(validation, thresholds, early["policy"])
        for extra, cooldown in itertools.product((0.0, 0.4, 0.8), (4.0, 8.0, 12.0)):
            result = combine(validation, initial, extra, cooldown)
            count += 1
            score = policy_rank(result)
            if score > rank:
                rank = score
                selected = {"early_thresholds": thresholds, "extra_seconds": extra, "merge_cooldown": cooldown}
    report = {"evaluated_policies": count, "validation_improved": selected is not None, "selected_policy": selected,
              "models": {"complete_history": {"path": str(FULL), "sha256": sha256(FULL)},
                         "initial_history": {"path": str(EARLY), "sha256": sha256(EARLY)}}, "splits": {}}
    for name, subset in (("selection_validation", validation),
                         ("test", [item for item in recordings if item.split == "test" and not item.manually_timed]),
                         ("annotated_test", [item for item in recordings if item.split == "test" and item.manually_timed])):
        old = baseline(subset)
        new = old if selected is None else combine(subset, initial_predictions(subset, selected["early_thresholds"], early["policy"]),
                                                   selected["extra_seconds"], selected["merge_cooldown"])
        report["splits"][name] = {"complete_history": old, "hybrid": new}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
