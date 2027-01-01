"""Measure identity consistency on annotated synthetic recordings."""

import argparse
import csv
import gzip
import json
import random
from collections import Counter
from pathlib import Path

import lap
import numpy as np

from app.review.tracking import collect_review_tracks, reliable_review_frames
from training.prepare_synthetic_detector import CLASS_TAGS, annotation_path, partition


def overlap(first, second):
    if not len(first) or not len(second):
        return np.empty((len(first), len(second)))
    a = np.asarray(first)[:, None, :]
    b = np.asarray(second)[None, :, :]
    intersection = np.maximum(0, np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])).prod(axis=-1)
    area_a = (a[..., 2:] - a[..., :2]).prod(axis=-1)
    area_b = (b[..., 2:] - b[..., :2]).prod(axis=-1)
    return intersection / np.maximum(area_a + area_b - intersection, 1e-9)


def identity_matches(pairs, gt_ids, predicted_ids):
    if not gt_ids or not predicted_ids:
        return 0
    gt_index = {identity: row for row, identity in enumerate(sorted(gt_ids))}
    pred_index = {identity: col for col, identity in enumerate(sorted(predicted_ids))}
    matrix = np.zeros((len(gt_index), len(pred_index)), dtype=float)
    for (gt, predicted), count in pairs.items():
        matrix[gt_index[gt], pred_index[predicted]] = count
    _, rows, _ = lap.lapjv(-matrix, extend_cost=True)
    return int(sum(matrix[index, column] for index, column in enumerate(rows) if column >= 0))


def evaluate_recording(dataset, row, weights, device, profiles=None):
    path = dataset / row["rgb_path"]
    annotation = annotation_path(dataset, row["annotations_path"])
    opener = gzip.open if annotation.suffix == ".gz" else open
    with opener(annotation, "rt", encoding="utf-8") as file:
        frames = {item["iteration"]: item["objects"] for item in json.load(file)["base"]}
    tracking = collect_review_tracks(path, weights, device=device, batch_size=4 if device.startswith("cuda") else 1,
                                     observe_stability=False)
    if profiles is not None:
        return {name: score_recording(path, row, frames, tracking if policy is None else {
            **tracking, "frames": reliable_review_frames(tracking["frames"], **policy)
        }) for name, policy in profiles.items()}
    return score_recording(path, row, frames, tracking)


def score_recording(path, row, frames, tracking):
    width, height = tracking["frame_width"], tracking["frame_height"]
    offset = int(row["annotations_start_offset"])
    pairs, classified_pairs = Counter(), Counter()
    gt_ids, predicted_ids = set(), set()
    gt_count, predicted_count, matched_frames, missed_frames = 0, 0, 0, 0
    for frame in tracking["frames"]:
        objects = frames.get(offset + frame["source_frame"])
        if objects is None:
            missed_frames += 1
            continue
        matched_frames += 1
        gt = []
        for obj in objects:
            if obj.get("tag") not in CLASS_TAGS or not obj.get("2d_bbox"):
                continue
            (x1, y1), (x2, y2) = obj["2d_bbox"]
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            gt.append((int(obj["id"]), CLASS_TAGS[obj["tag"]], (x1 / width, y1 / height, x2 / width, y2 / height)))
        predicted = [(item["id"], item["detector_label"], item["box"]) for item in frame["tracks"]]
        gt_count += len(gt)
        predicted_count += len(predicted)
        gt_ids.update(item[0] for item in gt)
        predicted_ids.update(item[0] for item in predicted)
        iou = overlap([item[2] for item in gt], [item[2] for item in predicted])
        for gt_index, predicted_index in zip(*np.where(iou >= 0.5), strict=True):
            gt_id, gt_class, _ = gt[gt_index]
            pred_id, pred_class, _ = predicted[predicted_index]
            pairs[(gt_id, pred_id)] += 1
            if gt_class == pred_class:
                classified_pairs[(gt_id, pred_id)] += 1
    denominator = gt_count + predicted_count
    idtp = identity_matches(pairs, gt_ids, predicted_ids)
    classified_idtp = identity_matches(classified_pairs, gt_ids, predicted_ids)
    return {"path": str(path), "group": f"{row['map']}:{row['camera_position']}", "type": row["type"],
            "annotated_sampled_frames": matched_frames, "missing_annotation_frames": missed_frames,
            "gt_boxes": gt_count, "predicted_boxes": predicted_count, "identity_true_positives": idtp,
            "class_matched_identity_true_positives": classified_idtp,
            "idf1": 2 * idtp / denominator if denominator else None,
            "class_aware_idf1": 2 * classified_idtp / denominator if denominator else None}


def summarize(rows):
    denominator = sum(row["gt_boxes"] + row["predicted_boxes"] for row in rows)
    return {"recordings": len(rows), "idf1": 2 * sum(row["identity_true_positives"] for row in rows) / max(1, denominator),
            "class_aware_idf1": 2 * sum(row["class_matched_identity_true_positives"] for row in rows) / max(1, denominator),
            "annotated_frames": sum(row["annotated_sampled_frames"] for row in rows), "gt_boxes": sum(row["gt_boxes"] for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("data/focused-real-gpu-v1/detector/weights/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("data/target-accuracy-audit/tracking-pilot.json"))
    parser.add_argument("--per-split", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--compare-reliability", action="store_true", help="Select a track reliability filter on validation clips and evaluate it on test clips.")
    args = parser.parse_args()
    with (args.dataset / "metadata-synthetic.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    rng = random.Random(307895)
    report = {"method": "Clip-local global identity matching at IoU >= 0.5, sampled at the review tracking rate", "splits": {}}
    profiles = {"baseline": None}
    if args.compare_reliability:
        profiles.update({f"hits-{hits}-confidence-{confidence}": {"minimum_hits": hits, "minimum_confidence": confidence}
                         for hits in (3, 5, 8) for confidence in (0.25, 0.35, 0.45)})
    for split in ("val", "test"):
        selected = [row for row in rows if partition(row) == split]
        rng.shuffle(selected)
        used_groups, used_types, results = set(), set(), []
        comparisons = {name: [] for name in profiles}
        for row in selected:
            group = f"{row['map']}:{row['camera_position']}"
            if group in used_groups or row["type"] in used_types:
                continue
            if args.compare_reliability:
                evaluated = evaluate_recording(args.dataset, row, args.weights, args.device, profiles)
                for name, score in evaluated.items():
                    comparisons[name].append(score)
                result = evaluated["baseline"]
            else:
                result = evaluate_recording(args.dataset, row, args.weights, args.device)
            results.append(result)
            used_groups.add(group)
            used_types.add(row["type"])
            print(f"{split} {Path(row['rgb_path']).name}: IDF1 {result['idf1']:.1%}", flush=True)
            if len(results) >= args.per_split:
                break
        report["splits"][split] = {**summarize(results), "recording_results": results}
        if args.compare_reliability:
            report["splits"][split]["profiles"] = {name: {**summarize(scores), "recording_results": scores}
                                                  for name, scores in comparisons.items()}
            if split == "val":
                winner = max(profiles, key=lambda name: summarize(comparisons[name])["idf1"])
                report["selected_profile"] = winner
                report["selected_policy"] = profiles[winner]
                profiles = {name: policy for name, policy in profiles.items() if name in ("baseline", winner)}
                print(f"Selected on validation: {winner}", flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: {name: value for name, value in result.items() if name != "recording_results"}
                      for key, result in report["splits"].items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
