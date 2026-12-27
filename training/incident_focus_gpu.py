"""Train visual incident evidence and a video-level fusion verifier on CUDA."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=Path("data/incident-focus-corpus-v1"))
    parser.add_argument("--run-name", default="incident-focus-gpu-v1")
    parser.add_argument("--detector-epochs", type=int, default=20)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA-enabled PyTorch is required for this training run.")
    if not (args.corpus / "preparation.json").is_file():
        raise SystemExit("Prepare the incident image and region datasets first.")
    print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA {torch.version.cuda}", flush=True)
    run = Path("data") / args.run_name
    run.mkdir(parents=True, exist_ok=True)
    image_weights = Path("models") / f"accident-image-{args.run_name}.pt"

    if not (run / "image/metrics.json").is_file():
        subprocess.run([sys.executable, "-u", "-m", "training.train_images", str(args.corpus / "images"),
                        "--pretrained", "models/accident-image-focused-real-gpu-v1.pt", "--image-size", "320",
                        "--epochs", "30", "--weak-dataset", "data/focused-real-frames/weak-images", "--device", "cuda:0",
                        "--output", str(image_weights), "--report-dir", str(run / "image")], check=True)
    else:
        print("Accident image classifier already completed.", flush=True)

    from ultralytics import YOLO, settings

    settings.update({"sync": False})
    detector = run / "region-detector"
    best = detector / "weights/best.pt"
    last = detector / "weights/last.pt"
    report = detector / "test-metrics.json"
    config = (args.corpus / "regions/dataset.yaml").resolve()
    if not report.is_file():
        print("Training the annotated accident-region detector on GPU.", flush=True)
        if last.is_file():
            checkpoint = torch.load(last, map_location="cpu", weights_only=False)
            if checkpoint.get("optimizer") is not None:
                YOLO(str(last)).train(resume=True, device=0)
        else:
            YOLO("models/yolo11n.pt").train(data=str(config), device=0, epochs=args.detector_epochs,
                imgsz=640, batch=8, workers=0, amp=True, project=str(run.resolve()), name="region-detector",
                exist_ok=True, seed=307895)
        result = YOLO(str(best)).val(data=str(config), split="test", device=0, imgsz=640, batch=8, workers=0)
        report.write_text(json.dumps({"device": "cuda:0", "checkpoint": str(best),
                                     "metrics": {key: float(value) for key, value in result.results_dict.items()}}, indent=2), encoding="utf-8")
    else:
        print("Accident-region detector already completed.", flush=True)

    if not (run / "fusion/metrics.json").is_file():
        subprocess.run([sys.executable, "-u", "-m", "training.train_incident_fusion",
                        "--images", str(image_weights), "--regions", str(best),
                        "--report-dir", str(run / "fusion"), "--output", f"models/incident-fusion-{args.run_name}.pt"], check=True)
    print("Incident verification improvement training completed.", flush=True)


if __name__ == "__main__":
    main()
