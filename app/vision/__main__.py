import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from sqlalchemy.orm import sessionmaker

from app.config import get_database_url, get_telegram_settings
from app.db.models import Incident
from app.db.session import create_database_engine
from app.incidents.service import record_verified_incident
from app.vision.verification import VerifiedEvent
from app.vision.video import YoloByteTracker, analyze_video


def _recording_time(value: str) -> datetime:
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError:
        raise argparse.ArgumentTypeError("use an ISO 8601 timestamp with an offset") from None
    if timestamp.utcoffset() is None:
        raise argparse.ArgumentTypeError("include a timezone, such as +08:00 or Z")
    return timestamp.astimezone(UTC)


def _event_key(
    video_digest: str, camera_id: str, recording_start: datetime, event: VerifiedEvent
) -> str:
    identity = (video_digest, camera_id, recording_start.isoformat(), event.contact_time, event.track_ids)
    return hashlib.sha256(json.dumps(identity).encode("utf-8")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyse recorded traffic footage with ResQVision.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("models/yolo11n.pt"))
    parser.add_argument("--device", default="cpu", help="Ultralytics device, such as cpu or 0")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--camera-id", type=str.strip)
    parser.add_argument("--camera-location", type=str.strip)
    parser.add_argument("--recording-start", type=_recording_time)
    parser.add_argument("--record", action="store_true", help="Write verified incidents to MySQL")
    parser.add_argument("--notify", action="store_true", help="Send Telegram alerts for recorded incidents")
    args = parser.parse_args()

    if not args.video.is_file():
        parser.error(f"video file does not exist: {args.video}")
    if not args.weights.is_file() or args.weights.suffix.lower() != ".pt":
        parser.error("supply a local YOLO .pt file with --weights")
    if args.image_size <= 0:
        parser.error("--image-size must be positive")
    if args.notify and not args.record:
        parser.error("--notify requires --record")
    if args.record and (not args.camera_id or args.recording_start is None):
        parser.error("--record requires --camera-id and --recording-start")
    if len(args.camera_id or "") > 100 or len(args.camera_location or "") > 255:
        parser.error("camera ID and location must be at most 100 and 255 characters respectively")

    engine = None
    sessions = None
    video_digest = None
    try:
        if args.record:
            url = get_database_url()
            if url is None:
                parser.error("configure the MySQL connection before using --record")
            if args.notify and get_telegram_settings() is None:
                parser.error("configure Telegram and the dashboard URL before using --notify")
            with args.video.open("rb") as video_file:
                video_digest = hashlib.file_digest(video_file, "sha256").hexdigest()
            engine = create_database_engine(url)
            sessions = sessionmaker(engine)

        def report(event: VerifiedEvent) -> None:
            payload = {"type": "verified_event", **asdict(event)}
            if sessions is not None:
                incident = Incident(
                    detected_at=args.recording_start + timedelta(seconds=event.contact_time),
                    camera_identifier=args.camera_id,
                    camera_location=args.camera_location,
                    confidence=Decimal(str(round(event.confidence, 5))),
                    source_event_key=_event_key(video_digest, args.camera_id, args.recording_start, event),
                )
                payload["incident_id"] = record_verified_incident(
                    sessions, incident, verified_at=datetime.now(UTC), send_alert=args.notify
                )
            print(json.dumps(payload), flush=True)

        tracker = YoloByteTracker(args.weights, device=args.device, image_size=args.image_size)
        summary = analyze_video(args.video, tracker, report)
        print(json.dumps({"type": "summary", **asdict(summary)}))
    except ModuleNotFoundError as error:
        raise SystemExit(f"Missing vision dependency {error.name}. Install requirements-vision.txt.") from None
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from None
    finally:
        if engine is not None:
            engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
