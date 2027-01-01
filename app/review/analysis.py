from dataclasses import asdict
from pathlib import Path

from app.review.models import (DEFAULT_MODEL_PROFILE, EXPERIMENTAL_FUSION, EXPERIMENTAL_METRICS, FOCUSED_VEHICLE,
                               LATEST_FUSION, LATEST_METRICS, ModelProfile)
from app.review.tracking import RELIABLE_TRACK_CONFIDENCE, RELIABLE_TRACK_HITS, collect_review_tracks, reliable_track_ids
from app.vision.contact_motion import ContactPolicy, camera_is_stable, confirm_contacts, contact_evidence
from app.vision.detail_prediction import predict_detail
from app.vision.image_evidence import ImageEvidenceClassifier, event_image_score, video_image_scores
from app.vision.learned_verification import FOLLOW_UP_STEPS
from app.vision.prediction import predict_video

ROOT = Path(__file__).resolve().parents[2]


def analyze_recording(video: Path, model_profile: ModelProfile = DEFAULT_MODEL_PROFILE) -> dict:
    weights = ROOT / "models/yolo11n.pt"
    focused = model_profile in ("latest", "focused", "focused-standard", "focused-fusion")
    if not focused and model_profile != "current":
        raise ValueError("Unknown model selection.")
    device = "cpu"
    vehicle_weights = ROOT / "models/vehicle-types-v2.pt"
    if not vehicle_weights.is_file():
        vehicle_weights = ROOT / "models/vehicle-types-v1.pt"
    tracking_weights = weights
    candidate_weights = ROOT / "models/accident-event-v1.pt"
    verifier_weights = ROOT / "models/accident-verifier-v4.pt"
    image_weights = ROOT / "models/accident-image-v2.pt"
    fusion = None
    if focused:
        import torch

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        tracking_weights = ROOT / "data/focused-real-gpu-v1/detector/weights/best.pt"
        vehicle_weights = ROOT / FOCUSED_VEHICLE
        candidate_weights = ROOT / "models/accident-event-full-focused-real-gpu-v1.pt"
        verifier_weights = ROOT / "models/accident-verifier-full-focused-real-gpu-v1.pt"
        image_weights = ROOT / "models/accident-image-focused-real-gpu-v1.pt"
        if model_profile in ("latest", "focused-fusion"):
            from app.vision.incident_fusion import load_fusion_checkpoint

            fusion_path, report = (
                (LATEST_FUSION, LATEST_METRICS) if model_profile == "latest"
                else (EXPERIMENTAL_FUSION, EXPERIMENTAL_METRICS)
            )
            fusion = ROOT / fusion_path
            if not (ROOT / report).is_file():
                raise FileNotFoundError("Incident fusion training is still in progress.")
            _, evidence_paths = load_fusion_checkpoint(fusion, ROOT)
            tracking_weights = evidence_paths["detector"]
            image_weights = evidence_paths["image"]
        required = (tracking_weights, vehicle_weights, image_weights)
        if fusion is None:
            required += (candidate_weights, verifier_weights)
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(path)
    tracking = collect_review_tracks(video, tracking_weights, vehicle_weights, device=device,
                                     batch_size=4 if device == "cuda:0" else 1) if focused else collect_review_tracks(video, weights, vehicle_weights)
    contacts = confirm_contacts(contact_evidence(tracking["frames"], tracking["frame_width"], tracking["frame_height"]),
                                ContactPolicy()) if camera_is_stable(tracking["camera_motion"]) else []
    detail_candidate = ROOT / "models/accident-detail-event-v2.pt"
    detail_verifier = ROOT / "models/accident-detail-verifier-v2.pt"
    if fusion is not None:
        from app.vision.incident_fusion import predict_fused

        prediction = predict_fused(video, tracking, fusion, ROOT, device)
        verification_model = "Latest Model" if model_profile == "latest" else "GPU visual and motion verifier"
        events = [{**asdict(event), "source": verification_model} for event in prediction.events]
    elif model_profile == "focused":
        detail_candidate = ROOT / "models/accident-detail-event-full-focused-real-gpu-v1.pt"
        detail_verifier = ROOT / "models/accident-detail-verifier-full-focused-real-gpu-v1.pt"
        prediction = predict_detail(video, tracking, tracking_weights, detail_candidate, detail_verifier)
        verification_model = "GPU detailed verifier"
        events = [{**asdict(event), "source": verification_model} for event in prediction.events]
    else:
        # Standard focused temporal weights require the original YOLO features.
        legacy = predict_video(video, weights, candidate_weights, verifier_weights, max_seconds=300, device=device) if focused else predict_video(video, weights, candidate_weights, verifier_weights, max_seconds=300)
        prediction = legacy
        verification_model = "Focused verifier (original YOLO features)" if focused else "Verifier v4"
        events = [{**asdict(event), "source": verification_model} for event in legacy.events]
        if not focused and detail_candidate.is_file() and detail_verifier.is_file():
            prediction = predict_detail(video, tracking, weights, detail_candidate, detail_verifier)
            verification_model = "Detailed verifier v2 + v4"
            for event in prediction.events:
                contact = min(contacts, key=lambda item: abs(item.contact_time - event.contact_time), default=None)
                if contact is None or abs(contact.contact_time - event.contact_time) > 1:
                    continue
                if any(abs(previous["contact_time"] - event.contact_time) <= 1 for previous in events):
                    continue
                events.append({**asdict(event), "contact_time": contact.contact_time,
                               "verification_time": max(event.verification_time, contact.verification_time),
                               "source": "Detailed verifier + close contact", "track_ids": contact.track_ids})
    image_scores = []
    image_model = None
    if image_weights.is_file():
        classifier = ImageEvidenceClassifier(image_weights, device=device) if focused else ImageEvidenceClassifier(image_weights)
        image_scores = video_image_scores(video, classifier)
        label = "Latest " if model_profile == "latest" else "Focused " if focused else ""
        image_model = f"{label}YOLO11n-cls · {classifier.image_size}px"
    candidate = [
        {"time": round(float(time), 4), "score": round(float(score), 4)}
        for time, score in zip(prediction.times, prediction.candidate_scores, strict=True)
    ]
    confirmation = [
        {"time": round(float(time), 4), "score": round(float(score), 4)}
        for time, score in zip(prediction.times[FOLLOW_UP_STEPS:], prediction.confirmation_scores, strict=True)
    ]
    reliability = None
    if focused:
        # The temporal verifier uses its original observations. The focused
        # dashboard uses recording-level reliability to suppress transient IDs.
        reliable = reliable_track_ids(tracking["frames"])
        for frame in tracking["frames"]:
            for track in frame["tracks"]:
                track["reliable"] = track["id"] in reliable
        reliability = {"minimum_hits": RELIABLE_TRACK_HITS, "minimum_mean_confidence": RELIABLE_TRACK_CONFIDENCE,
                       "reliable_users": len(reliable)}
    return {
        **tracking,
        "tracking_reliability": reliability,
        "model_profile": model_profile,
        "detector_model": "Focused YOLO11" if focused else "YOLO11",
        "device": device,
        "verification_model": verification_model,
        "contact_evidence": [asdict(contact) for contact in contacts],
        "candidate": candidate,
        "confirmation": confirmation,
        "events": [{**event, "image_score": event_image_score(image_scores, event["contact_time"], event["verification_time"])}
                   for event in sorted(events, key=lambda event: event["contact_time"])],
        "image_evidence": [{"time": round(point["time"], 4), "score": round(point["score"], 4)} for point in image_scores],
        "image_model": image_model,
        "candidate_threshold": prediction.candidate_threshold,
        "confirmation_threshold": prediction.confirmation_threshold,
        "candidate_windows": int((prediction.candidate_scores >= prediction.candidate_threshold).sum()),
    }
