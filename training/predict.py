import argparse
import json
from dataclasses import asdict
from pathlib import Path

from app.vision.prediction import predict_video


def main() -> int:
    parser = argparse.ArgumentParser(description="Preview the experimental trained accident model.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("models/accident-event-v1.pt"))
    parser.add_argument("--weights", type=Path, default=Path("models/yolo11n.pt"))
    parser.add_argument("--verifier", type=Path, default=Path("models/accident-verifier-v4.pt"))
    parser.add_argument("--baseline", action="store_true", help="Use the original score-only verifier")
    args = parser.parse_args()
    if not all(path.is_file() for path in (args.video, args.checkpoint, args.weights)):
        parser.error("Supply an existing video, accident checkpoint, and detector weights.")
    if not args.baseline and not args.verifier.is_file():
        parser.error("Supply a trained incident verifier or use --baseline.")
    try:
        prediction = predict_video(args.video, args.weights, args.checkpoint, None if args.baseline else args.verifier)
    except ValueError as error:
        parser.error(str(error))
    for event in prediction.events:
        print(json.dumps({"type": "verified_event", **asdict(event)}))
    print(json.dumps({"type": "summary", "windows": len(prediction.times), "verified_events": len(prediction.events)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
