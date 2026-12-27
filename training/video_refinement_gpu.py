"""Queue real-video model refinement behind the existing GPU verification run."""

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

from training.prepare_video_refinement import RUN


PREVIOUS = Path("data/incident-real-refinement-v1")
PREVIOUS_REGION = PREVIOUS / "region-detector/weights/best.pt"
PREVIOUS_IMAGE = Path("models/accident-image-incident-focus-gpu-v1.pt")


def wait_for_predecessors():
    required = (RUN / "preparation.json", PREVIOUS / "fusion/metrics.json")
    while True:
        pending = [str(path) for path in required if not path.is_file()]
        if not pending:
            return
        print(f"Waiting for footage preparation and the current GPU run: {', '.join(pending)}", flush=True)
        time.sleep(60)


def train_regions(epochs, size):
    import torch
    from ultralytics import YOLO, settings

    report_path = RUN / "region-metrics.json"
    if report_path.is_file():
        return json.loads(report_path.read_text(encoding="utf-8"))
    settings.update({"sync": False})
    config = RUN / "regions/dataset.yaml"
    directory = RUN / "region-detector"
    last, best = directory / "weights/last.pt", directory / "weights/best.pt"

    def evaluate(weights, split):
        result = YOLO(str(weights)).val(data=str(config.resolve()), split=split, imgsz=size, batch=6, workers=0,
                                       device=0, plots=False, project=str(RUN.resolve()),
                                       name=f"evaluation-{weights.parent.parent.parent.name}-{split}", exist_ok=True)
        return {key: float(value) for key, value in result.results_dict.items()}

    baseline_path = RUN / "region-baseline.json"
    if baseline_path.is_file():
        before = json.loads(baseline_path.read_text(encoding="utf-8"))
    else:
        before = {split: evaluate(PREVIOUS_REGION, split) for split in ("val", "test")}
        baseline_path.write_text(json.dumps(before, indent=2), encoding="utf-8")
    print("Fine-tuning real accident regions from higher-resolution video frames.", flush=True)
    if last.is_file():
        checkpoint = torch.load(last, map_location="cpu", weights_only=False)
        if checkpoint.get("optimizer") is not None:
            YOLO(str(last)).train(resume=True, device=0)
    else:
        YOLO(str(PREVIOUS_REGION)).train(data=str(config.resolve()), device=0, epochs=epochs, imgsz=size,
            batch=6, workers=0, amp=True, optimizer="AdamW", lr0=0.0006, mosaic=0.25, close_mosaic=4,
            project=str(RUN.resolve()), name="region-detector", exist_ok=True, seed=307895, patience=6)
    after = {split: evaluate(best, split) for split in ("val", "test")}
    metrics = {"device": "cuda:0", "image_size": size, "before": before, "after": after, "checkpoint": str(best),
               "validation_improved": after["val"]["metrics/mAP50(B)"] > before["val"]["metrics/mAP50(B)"]}
    report_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region-epochs", type=int, default=12)
    parser.add_argument("--region-size", type=int, default=960)
    args = parser.parse_args()
    wait_for_predecessors()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("GPU training requires CUDA.")
    print(f"Starting queued footage refinement on {torch.cuda.get_device_name(0)}", flush=True)
    image_report = RUN / "image/metrics.json"
    if not image_report.is_file():
        subprocess.run([sys.executable, "-u", "-m", "training.train_video_images"], check=True)
    images = json.loads(image_report.read_text(encoding="utf-8"))
    regions = train_regions(args.region_epochs, args.region_size)
    gc.collect()
    torch.cuda.empty_cache()
    image_weights = Path(images["model"]) if images["validation_improved"] else PREVIOUS_IMAGE
    region_weights = Path(regions["checkpoint"]) if regions["validation_improved"] else PREVIOUS_REGION
    report = {"image_checkpoint": str(image_weights), "region_checkpoint": str(region_weights),
              "image_validation_improved": images["validation_improved"], "region_validation_improved": regions["validation_improved"]}
    if images["validation_improved"] or regions["validation_improved"]:
        fusion_report = RUN / "fusion/metrics.json"
        if not fusion_report.is_file():
            subprocess.run([sys.executable, "-u", "-m", "training.train_incident_fusion", "--images", str(image_weights),
                            "--regions", str(region_weights), "--report-dir", str(RUN / "fusion"),
                            "--output", "models/incident-fusion-video-refinement-v2.pt"], check=True)
        report["fusion_report"] = str(fusion_report)
    else:
        report["fusion_report"] = str(PREVIOUS / "fusion/metrics.json")
    (RUN / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Video refinement experiment finished.", flush=True)


if __name__ == "__main__":
    main()
