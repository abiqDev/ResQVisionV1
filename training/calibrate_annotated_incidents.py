"""Calibrate the manually refined verifier on the original validation recordings."""

import itertools
import json
from pathlib import Path

import numpy as np
import torch

from training.__main__ import load_clips
from training.train_annotated_incidents import BASE_FUSION, MOTION_CACHE, VISUAL_CACHE, predictions
from training.train_incident_fusion import collect, score_set


RUN = Path("data/incident-manual-annotations-v1")
TUNED = Path("models/incident-fusion-manual-annotations-v1.pt")
OUTPUT = Path("models/incident-fusion-manual-calibrated-v1.pt")


def main():
    torch.set_num_threads(4)
    old = torch.load(BASE_FUSION, weights_only=True, map_location="cpu")
    tuned = torch.load(TUNED, weights_only=True, map_location="cpu")
    paths = {name: Path(item["path"]) for name, item in old["evidence"].items()}
    clips = load_clips(RUN / "manifest.csv", paths["detector"], 1280, MOTION_CACHE, "cuda:0", True, True)
    clips = [clip for clip in clips if clip.split in ("validation", "test") and not clip.weak_accident]
    evidence, base, _, _ = collect(clips, paths, VISUAL_CACHE, "cuda:0")
    parts = {split: [item for item in evidence if item.clip.split == split] for split in ("validation", "test")}
    validation = parts["validation"]
    old_candidate, old_verifier = predictions(old, validation)
    new_candidate, verifier = predictions(tuned, validation)
    choices = []
    positives = [(item, index) for index, item in enumerate(validation) if item.clip.accident is not None]
    for source, scores in (("previous", old_candidate), ("fine_tuned", new_candidate)):
        for threshold in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            near = sum(np.any((scores[index] >= threshold) & (np.abs(item.clip.times - item.clip.accident) <= 1.0))
                       for item, index in positives) / len(positives)
            if near < 0.9:
                continue
            for confirm, cooldown, quiet in itertools.product((0.45, 0.55, 0.65, 0.75, 0.85, 0.9, 0.95), (8.0, 12.0), (3, 5)):
                policy = {"thresholds": (threshold, confirm), "cooldown_seconds": cooldown, "quiet_reset_steps": quiet}
                result = score_set(validation, scores, verifier, base, policy)
                precision, recall = result["precision"] or 0.0, result["recall"] or 0.0
                f1 = 2 * precision * recall / max(1e-9, precision + recall)
                key = (result["false_positive_rate"] <= 0.05, f1, recall, precision, -result["false_positive_rate"])
                choices.append((key, source, policy, result))
        print(f"Evaluated {source} candidate policies on independent validation clips.", flush=True)
    if not choices:
        raise ValueError("No candidate threshold achieved 90% validation coverage.")
    _, source, policy, selected = max(choices, key=lambda item: item[0])
    checkpoint = {"candidate": (old if source == "previous" else tuned)["candidate"], "verifier": tuned["verifier"],
                  "evidence": tuned["evidence"], "policy": policy}
    report = {"candidate_source": source, "policy": policy, "validation_choices": len(choices), "splits": {}}
    for split, items in parts.items():
        report["splits"][split] = {"previous": score_set(items, *predictions(old, items), base, old["policy"]),
                                  "manual_fine_tuned": score_set(items, *predictions(tuned, items), base, tuned["policy"]),
                                  "calibrated": score_set(items, *predictions(checkpoint, items), base, policy)}
    print(json.dumps(report, indent=2), flush=True)
    temporary = OUTPUT.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(OUTPUT)
    (RUN / "calibration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
