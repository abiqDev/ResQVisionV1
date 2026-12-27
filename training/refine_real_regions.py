"""Adapt the accident-region model to true real-camera collision annotations."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch
from ultralytics import YOLO, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--image-size", type=int, default=832)
    parser.add_argument("--run", type=Path, default=Path("data/incident-real-refinement-v1"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the real-region refinement.")
    print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA {torch.version.cuda}", flush=True)
    settings.update({"sync": False})
    config = Path("data/real-accident-regions-v1/dataset.yaml").resolve()
    starting = Path("data/incident-focus-gpu-v1/region-detector/weights/best.pt")
    run = args.run
    run.mkdir(parents=True, exist_ok=True)
    report_path = run / "metrics.json"
    before_path = run / "baseline.json"
    directory = run / "region-detector"
    last, best = directory / "weights/last.pt", directory / "weights/best.pt"

    def evaluate(weights, split):
        model = YOLO(str(weights))
        result = model.val(data=str(config), split=split, device=0, imgsz=args.image_size, batch=8,
                           workers=0, plots=False, project=str(run.resolve()), name=f"{weights.parent.parent.name}-{split}", exist_ok=True)
        return {key: float(value) for key, value in result.results_dict.items()}

    if not before_path.is_file():
        print(f"Measuring baseline at {args.image_size}px on real validation and test images.", flush=True)
        before = {split: evaluate(starting, split) for split in ("val", "test")}
        before_path.write_text(json.dumps(before, indent=2), encoding="utf-8")
    else:
        before = json.loads(before_path.read_text(encoding="utf-8"))
    if not report_path.is_file():
        print("Fine-tuning with real collision boxes and real normal-traffic images.", flush=True)
        if last.is_file():
            checkpoint = torch.load(last, map_location="cpu", weights_only=False)
            if checkpoint.get("optimizer") is not None:
                YOLO(str(last)).train(resume=True, device=0)
        else:
            YOLO(str(starting)).train(data=str(config), device=0, epochs=args.epochs, imgsz=args.image_size,
                batch=8, workers=0, amp=True, optimizer="AdamW", lr0=0.001, mosaic=0.5, close_mosaic=5,
                project=str(run.resolve()), name="region-detector", exist_ok=True, seed=307895, patience=8)
        after = {split: evaluate(best, split) for split in ("val", "test")}
        report = {"device": "cuda:0", "image_size": args.image_size, "before": before, "after": after,
                  "checkpoint": str(best), "validation_improved": after["val"]["metrics/mAP50(B)"] > before["val"]["metrics/mAP50(B)"]}
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    else:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["validation_improved"] and not (run / "fusion/metrics.json").is_file():
        print("Real-image validation improved; retraining the visual and motion verifier.", flush=True)
        subprocess.run([sys.executable, "-u", "-m", "training.train_incident_fusion",
                        "--images", "models/accident-image-incident-focus-gpu-v1.pt", "--regions", str(best),
                        "--report-dir", str(run / "fusion"), "--output", "models/incident-fusion-real-refinement-v1.pt"], check=True)
    print("Real-region refinement experiment finished.", flush=True)


if __name__ == "__main__":
    main()
