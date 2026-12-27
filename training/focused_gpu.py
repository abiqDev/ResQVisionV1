"""Train each learned model with the selected real-video corpus on CUDA."""

import argparse
import subprocess
import sys
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="focused-real-gpu-v1")
    parser.add_argument("--manifest", type=Path, default=Path("data/focused-real-manifest.csv"))
    parser.add_argument("--frames", type=Path, default=Path("data/focused-real-frames"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable in this Python environment.")
    print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA {torch.version.cuda}", flush=True)
    run = Path("data") / args.run_name
    run.mkdir(parents=True, exist_ok=True)
    if not (args.frames / "preparation.json").is_file():
        raise SystemExit("Complete training.prepare_focused_frames before starting this run.")

    def module(name, *arguments, report: Path | None = None):
        if report is not None and report.is_file():
            print(f"Already completed: {report}", flush=True)
            return
        print(f"\nStarting {name}: {' '.join(map(str, arguments))}", flush=True)
        subprocess.run([sys.executable, "-u", "-m", name, *map(str, arguments)], check=True)

    tag = args.run_name
    module("training.train_images", args.frames / "accident-images", "--image-size", 320, "--epochs", 30,
           "--weak-dataset", args.frames / "weak-images", "--device", "cuda:0", "--output", f"models/accident-image-{tag}.pt", "--report-dir", run / "image", report=run / "image/metrics.json")
    module("training.train_vehicles", "data/vehicle-crops-v1", "--extra-training", "data/vehicle-extra-v2",
           "--extra-training", args.frames / "vehicle-crops", "--extra-limit-per-class", 300,
           "--corrections", "data/vehicle-corrections-v2", "--low-resolution", "--epochs", 35,
           "--device", "cuda:0", "--output", f"models/vehicle-types-{tag}.pt", "--report-dir", run / "vehicles", report=run / "vehicles/metrics.json")
    common = ("--run-name", tag, "--full-manifest", args.manifest)
    # Prioritize the accident detector and temporal verifier before the longer
    # object-detection and detailed-tracking stages.
    module("training.gpu_train", *common, "--stage", "full", "--feature-cache", "data/accident-training-v1/features", "--train-window", 10)
    module("training.gpu_train", *common, "--stage", "detector", "--detector-data", args.frames / "detector.yaml",
           "--detector-pretrained", "data/gpu-v1/detector/weights/best.pt")
    module("training.gpu_train", *common, "--stage", "full-detail", "--detail-weights", run / "detector/weights/best.pt")
    print("Focused GPU training completed.", flush=True)


if __name__ == "__main__":
    main()
