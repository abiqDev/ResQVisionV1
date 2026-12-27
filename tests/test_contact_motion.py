import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from app.vision.camera_motion import CameraStability
from app.vision.contact_motion import ContactPolicy, camera_is_stable, confirm_contacts, contact_evidence


def frames(collision: bool):
    result = []
    for step in range(21):
        time = step / 20
        if collision:
            first = (10 + 80 * time, 50) if time <= 0.5 else (50 + 40 * (time - 0.5), 50 + 40 * (time - 0.5))
            second = (50, 10 + 80 * time) if time <= 0.5 else first
        else:
            first, second = (10 + 60 * time, 50), (22 + 60 * time, 50)
        tracks = []
        for identity, (x, y) in enumerate((first, second), 1):
            tracks.append({"id": identity, "label": "car", "confidence": 0.9,
                           "box": [(x - 10) / 200, (y - 10) / 200, (x + 10) / 200, (y + 10) / 200]})
        result.append({"time": time, "tracks": tracks})
    return result


def test_crossing_vehicles_with_observed_motion_change_generate_local_evidence():
    evidence = contact_evidence(frames(True), 200, 200)
    contacts = confirm_contacts(evidence, ContactPolicy())
    assert len(contacts) == 1
    assert contacts[0].track_ids == (1, 2)
    assert contacts[0].verification_time > contacts[0].contact_time


def test_parallel_overlapping_vehicles_do_not_confirm_contact():
    assert confirm_contacts(contact_evidence(frames(False), 200, 200), ContactPolicy()) == []


def test_camera_stability_requires_observed_stable_background():
    assert not camera_is_stable(None)
    assert not camera_is_stable(0.8)
    stability = CameraStability()
    image = np.random.default_rng(42).integers(0, 255, (180, 320, 3), dtype=np.uint8)
    for step in range(6):
        stability.observe(image, step / 4)
    assert camera_is_stable(stability.score())
