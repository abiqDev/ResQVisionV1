"""Retrain ResQVision's learned components sequentially on the laptop GPU."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="gpu-v1")
    parser.add_argument("--detector-data", type=Path, default=Path("data/synthetic-detector-v1/dataset.yaml"))
    parser.add_argument("--detector-epochs", type=int, default=20)
    parser.add_argument("--detector-pretrained", type=Path, default=Path("models/yolo11n.pt"))
    parser.add_argument("--detail-weights", type=Path, default=Path("models/yolo11n.pt"), help="Detector weights used to extract detailed tracking features.")
    parser.add_argument("--full-manifest", type=Path, default=Path("data/full-video-manifest.csv"))
    parser.add_argument("--feature-cache", type=Path, help="Reuse the existing cache for the standard temporal profile.")
    parser.add_argument("--train-window", type=float, help="Limit the standard supervised training clip duration.")
    parser.add_argument("--stage", choices=("all", "heads", "detector", "full", "full-detail"), default="all")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this run. Install CUDA-enabled PyTorch in .venv-gpu.")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}", flush=True)
    # Confirm the runtime can execute actual operations on this GPU.
    print(f"CUDA check: {(torch.ones(4, device='cuda:0') * 2).sum().item()}", flush=True)
    tag = args.run_name
    run = Path("data") / tag
    run.mkdir(parents=True, exist_ok=True)
    models = Path("models")

    def module(name, *arguments, report):
        if report.is_file():
            print(f"Already completed: {name} ({report})", flush=True)
            return
        command = [sys.executable, "-u", "-m", name, *map(str, arguments), "--device", "cuda:0"]
        print(f"\nTraining {name}", flush=True)
        subprocess.run(command, check=True)

    if args.stage in ("all", "heads"):
        module("training.train_images", "data/accident-images-v1", "--image-size", "320", "--epochs", "30",
               "--output", models / f"accident-image-{tag}.pt", "--report-dir", run / "image", report=run / "image/metrics.json")
        module("training.train_vehicles", "data/vehicle-crops-v1", "--extra-training", "data/vehicle-extra-v2",
               "--corrections", "data/vehicle-corrections-v2", "--low-resolution", "--epochs", "35",
               "--output", models / f"vehicle-types-{tag}.pt", "--report-dir", run / "vehicles", report=run / "vehicles/metrics.json")
        candidate = models / f"accident-event-{tag}.pt"
        module("training", "data/verification-v4.csv", "--run-dir", run / "event", "--checkpoint", candidate,
               "--cache-dir", "data/accident-training-v1/features", "--image-size", "320", report=run / "event/metrics.json")
        module("training.verify", "data/verification-v4.csv", "--candidate", candidate,
               "--cache-dir", "data/accident-training-v1/features", "--run-dir", run / "verification",
               "--checkpoint", models / f"accident-verifier-{tag}.pt", report=run / "verification/metrics.json")
        module("training.train_detail_verifier", "storage/detail-training-pts", "storage/detail-contact-eval-pts",
               "--candidate", models / f"accident-detail-event-{tag}.pt", "--verifier", models / f"accident-detail-verifier-{tag}.pt",
               "--output", run / "detail", report=run / "detail/metrics.json")

    if args.stage in ("all", "detector"):
        if not args.detector_data.is_file():
            raise SystemExit(f"Prepare synthetic detector data first: {args.detector_data}")
        from ultralytics import YOLO

        directory = run / "detector"
        last = directory / "weights/last.pt"
        best = directory / "weights/best.pt"
        report = directory / "test-metrics.json"
        if report.is_file():
            print(f"Already completed: {report}", flush=True)
        else:
            if last.is_file():
                checkpoint = torch.load(last, map_location="cpu", weights_only=False)
                if checkpoint.get("optimizer") is not None:
                    YOLO(str(last)).train(resume=True, device=0)
            else:
                YOLO(str(args.detector_pretrained)).train(data=str(args.detector_data.resolve()), device=0,
                    epochs=args.detector_epochs, imgsz=640, batch=4, workers=0, amp=True,
                    project=str(run.resolve()), name="detector", exist_ok=True, seed=307895)
            metrics = YOLO(str(best)).val(data=str(args.detector_data.resolve()), split="test", device=0, imgsz=640, batch=4, workers=0)
            report.write_text(json.dumps({"device": "cuda:0", "gpu": torch.cuda.get_device_name(0),
                "checkpoint": str(best), "metrics": {key: float(value) for key, value in metrics.results_dict.items()}}, indent=2), encoding="utf-8")

    if args.stage in ("all", "full"):
        if not args.full_manifest.is_file():
            raise SystemExit(f"Prepare the full video manifest first: {args.full_manifest}")
        candidate = models / f"accident-event-full-{tag}.pt"
        cache = args.feature_cache or run / "full-features"
        window_options = ("--train-window", args.train_window) if args.train_window is not None else ()
        module("training", args.full_manifest, "--run-dir", run / "full-event", "--checkpoint", candidate,
               "--cache-dir", cache, "--image-size", "320", "--skip-unusable", *window_options, report=run / "full-event/metrics.json")
        module("training.verify", args.full_manifest, "--candidate", candidate, "--cache-dir", cache,
               "--run-dir", run / "full-verification", "--checkpoint", models / f"accident-verifier-full-{tag}.pt",
               "--skip-unusable", report=run / "full-verification/metrics.json")

    if args.stage in ("all", "full-detail"):
        if not args.full_manifest.is_file():
            raise SystemExit(f"Prepare the full video manifest first: {args.full_manifest}")
        if not args.detail_weights.is_file():
            raise SystemExit(f"Detailed tracking detector is missing: {args.detail_weights}")
        candidate = models / f"accident-detail-event-full-{tag}.pt"
        cache = run / "full-detail-features"
        module("training", args.full_manifest, "--run-dir", run / "full-detail-event", "--checkpoint", candidate,
               "--weights", args.detail_weights, "--cache-dir", cache, "--detail", "--skip-unusable", report=run / "full-detail-event/metrics.json")
        module("training.verify", args.full_manifest, "--candidate", candidate, "--cache-dir", cache,
               "--weights", args.detail_weights, "--run-dir", run / "full-detail-verification", "--checkpoint", models / f"accident-detail-verifier-full-{tag}.pt",
               "--skip-unusable", report=run / "full-detail-verification/metrics.json")


if __name__ == "__main__":
    main()
