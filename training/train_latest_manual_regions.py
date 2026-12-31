"""Refine Latest Model with manually recovered accident-region bounding boxes."""

import argparse
import json
import random
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO, settings

from app.review.models import LATEST_FUSION, LATEST_METRICS
from app.vision.incident_fusion import load_fusion_checkpoint, sha256
from training.__main__ import load_clips
from training.prepare_manual_regions import REAL, RUN, digest, prepare
from training.prepare_video_refinement import link
from training.train_annotated_incidents import BASE_MANIFEST, MOTION_CACHE, prepare_annotations, read_rows
from training.train_side_collision_annotations import policy_rank, train_branch


ROOT = Path(__file__).resolve().parents[1]
HIGH_RES = Path("data/video-refinement-v2/regions/images/train")
OUTPUT = Path("models/incident-fusion-manual-regions-v1.pt")


def build_training_corpus(annotations, repeats, run=RUN, full_real_replay=False):
    folder = run / "corpus"
    report_path = run / "training-corpus.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["manual_repeats"] != repeats or report.get("full_real_replay", False) != full_real_replay:
            raise ValueError("The existing training corpus uses a different manual sampling weight.")
        return report
    images, labels = folder / "images/train", folder / "labels/train"
    manual = [row for row in annotations["annotations"] if row["split"] == "train"]
    if not manual:
        raise ValueError("No manual region labels are eligible for training.")
    annotated_hashes = {row["sha256"] for row in annotations["annotations"]}

    def add(image, annotation, key):
        link(image, images / f"{key}.jpg")
        link(annotation, labels / f"{key}.txt")

    normal, positive = [], []
    for label in sorted((REAL / "labels/train").glob("*.txt")):
        image = HIGH_RES / f"{label.stem}.jpg"
        if not image.is_file():
            image = REAL / "images/train" / image.name
        if digest(image) in annotated_hashes:
            continue
        (positive if label.read_text(encoding="utf-8").strip() else normal).append((image, label))
    # Replay every true real positive and an equally large random selection of
    # backgrounds. Repeated clean manual images give their corrected boxes
    # more weight while Ultralytics supplies geometric/appearance augmentation.
    rng = random.Random(307895)
    if not full_real_replay:
        normal = rng.sample(normal, min(len(normal), len(positive)))
    for image, annotation in positive + normal:
        add(image, annotation, f"real_{image.stem}")
    for item in manual:
        image = Path(item["image"])
        label = run / "manual/labels/train" / f"{image.stem}.txt"
        for repeat in range(repeats):
            add(image, label, f"manual_{image.stem}_{repeat:02d}")
    config = {"path": folder.resolve().as_posix(), "train": "images/train", "val": (REAL / "images/val").resolve().as_posix(),
              "test": (REAL / "images/test").resolve().as_posix(), "names": ["accident"]}
    (folder / "dataset.yaml").write_text(json.dumps(config, indent=2), encoding="utf-8")
    report = {"unique_manual_training_images": len(manual), "manual_repeats": repeats, "full_real_replay": full_real_replay,
              "weighted_manual_images": len(manual)*repeats,
              "real_accident_replay_images": len(positive), "real_background_replay_images": len(normal),
              "total_training_images": len(positive)+len(normal)+len(manual)*repeats}
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def region_training(start, image_size, epochs, run=RUN):
    report_path = run / "region-metrics.json"
    if report_path.is_file():
        return json.loads(report_path.read_text(encoding="utf-8"))
    settings.update({"sync": False})
    config = run / "corpus/dataset.yaml"
    directory = run / "region-detector"
    best, last = directory / "weights/best.pt", directory / "weights/last.pt"

    def evaluate(weights, role):
        results = {}
        detector = YOLO(str(weights))
        for source, dataset in (("real", REAL / "dataset.yaml"), ("manual", run / "manual/dataset.yaml")):
            for split in ("val", "test"):
                if source == "manual" and not list((run / "manual/images" / split).glob("*.jpg")):
                    continue
                result = detector.val(data=str(dataset.resolve()), split=split, device=0, imgsz=image_size, batch=8, workers=0,
                                      plots=False, project=str(run.resolve()), name=f"{role}-{source}-{split}", exist_ok=True)
                results[f"{source}/{split}"] = {key: float(value) for key, value in result.results_dict.items()}
        return results

    baseline_path = run / "region-baseline.json"
    if baseline_path.is_file():
        before = json.loads(baseline_path.read_text(encoding="utf-8"))
    else:
        before = evaluate(start, "latest-before")
        baseline_path.write_text(json.dumps(before, indent=2), encoding="utf-8")
    print(f"Refining the latest accident-region model at {image_size}px using the recovered boxes.", flush=True)
    if last.is_file():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        if saved.get("optimizer") is not None:
            YOLO(str(last)).train(resume=True, device=0)
    else:
        YOLO(str(start)).train(data=str(config.resolve()), device=0, epochs=epochs, imgsz=image_size, batch=8, workers=0,
                               amp=True, optimizer="AdamW", lr0=0.0004, mosaic=0.2, close_mosaic=4, scale=0.35,
                               project=str(run.resolve()), name="region-detector", exist_ok=True, seed=307895, patience=6)
    after = evaluate(best, "manual-after")
    report = {"source_checkpoint": str(start), "checkpoint": str(best), "image_size": image_size, "before": before, "after": after,
              "validation_improved": after["real/val"]["metrics/mAP50(B)"] > before["real/val"]["metrics/mAP50(B)"]}
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def retrain_verifier(latest, region_checkpoint, run=RUN, output=OUTPUT):
    report_path = run / "fusion/metrics.json"
    if report_path.is_file():
        return json.loads(report_path.read_text(encoding="utf-8"))
    folder = run / "fusion"
    folder.mkdir(parents=True, exist_ok=True)
    snapshot = Path("data/incident-mixed-annotations-v4/annotations.csv")
    manifest = folder / "manifest.csv"
    annotated, _ = prepare_annotations(snapshot, manifest)
    original = {Path(row["path"]).resolve(): row for row in read_rows(BASE_MANIFEST)}
    heldout = {Path(row["path"]).resolve(): float(row["accident_seconds"]) for row in read_rows(snapshot)
               if row["accident_seconds"].strip() and original.get(Path(row["path"]).resolve(), {}).get("split") in ("validation", "test")}
    # Warm-start the same temporal heads with the newly trained region evidence.
    seed = dict(latest)
    seed["evidence"] = dict(latest["evidence"])
    seed["evidence"]["regions"] = {"path": region_checkpoint.resolve().relative_to(ROOT).as_posix(), "sha256": sha256(region_checkpoint)}
    seed_path = folder / "seed.pt"
    torch.save(seed, seed_path)
    detector = ROOT / seed["evidence"]["detector"]["path"]
    clips = load_clips(manifest, detector, 1280, MOTION_CACHE, "cuda:0", True, True)
    branch = train_branch("matched-verifier", seed_path, folder / "visual-cache", clips, annotated, heldout, 15, folder,
                          include_annotated_validation=True, balance_annotations=True)
    baseline_report = json.loads((ROOT / LATEST_METRICS).read_text(encoding="utf-8"))
    baseline = baseline_report["configurations"][baseline_report["selected_configuration"]]
    improved = policy_rank(branch["selection_validation"]) > policy_rank(baseline["selection_validation"])
    shutil.copyfile(branch["checkpoint"], output)
    report = {"checkpoint": str(output), "validation_improved": improved, "latest_model_reference": baseline["splits"],
              "selected": branch["splits"], "selection_validation": branch["selection_validation"],
              "annotated_holdout": branch["side_collision_holdout"]}
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--image-size", type=int, default=832)
    parser.add_argument("--manual-repeats", type=int, default=8)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--include-training-folders", action="store_true")
    parser.add_argument("--full-real-replay", action="store_true")
    parser.add_argument("--auxiliary-evidence", action="store_true", help="Evaluate the refined region model alongside the existing region detector.")
    parser.add_argument("--annotations", type=Path, help="Use a saved impact-time CSV for dual-region verification training.")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this training run.")
    if args.manual_repeats < 1:
        parser.error("Use a positive sampling weight for the manual images.")
    torch.set_num_threads(4)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    latest, paths = load_fusion_checkpoint(ROOT / LATEST_FUSION, ROOT)
    annotations = prepare(args.run / "manual", args.include_training_folders)
    build_training_corpus(annotations, args.manual_repeats, args.run, args.full_real_replay)
    report = region_training(paths["regions"], args.image_size, args.epochs, args.run)
    torch.cuda.empty_cache()
    if args.auxiliary_evidence:
        from training.train_dual_region_fusion import TIMED_ANNOTATIONS, train_dual_region_fusion

        print("Evaluating both region detectors as complementary incident-verification evidence.", flush=True)
        train_dual_region_fusion(latest, Path(report["checkpoint"]), args.run / "fusion", args.output,
                                 annotations=args.annotations or TIMED_ANNOTATIONS)
    elif report["validation_improved"]:
        print("Real-region validation improved; retraining the compatible incident verifier.", flush=True)
        retrain_verifier(latest, Path(report["checkpoint"]), args.run, args.output)
    print("Manual accident-region refinement finished.", flush=True)


if __name__ == "__main__":
    main()
