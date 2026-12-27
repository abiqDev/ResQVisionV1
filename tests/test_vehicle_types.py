import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("torch")
pytest.importorskip("cv2")

from app.vision.vehicle_types import TrackTypeRefiner
from app.vision.verification import Track
from training.prepare_vehicles import overlap


class FakeClassifier:
    threshold = 0.6

    def __init__(self):
        self.calls = []

    def predict(self, crops):
        self.calls.append(len(crops))
        # First observation predicts van; next weakly favors car.
        return np.array([[0.01, 0.02, 0.01, 0.01, 0.95] if index == 0 else [0.01, 0.7, 0.01, 0.01, 0.27]
                         for index, _ in enumerate(crops)])


def records(tracks):
    return {"tracks": [{"id": track.id, "label": track.label, "detector_label": track.label, "type_confidence": None} for track in tracks]}


def test_vehicle_classification_preserves_id_and_averages_evidence():
    classifier = FakeClassifier()
    refiner = TrackTypeRefiner(classifier)
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    tracks = [Track(4, "car", (10, 10, 55, 55), 0.9), Track(5, "person", (0, 0, 20, 30), 0.8)]
    frames = []
    for index, seconds in enumerate((0.0, 0.1, 0.4)):
        refiner.observe(frame, tracks, seconds, index)
        frames.append(records(tracks))
    refiner.apply(frames)
    assert all(frame["tracks"][0]["label"] == "van" for frame in frames)
    assert frames[-1]["tracks"][1]["label"] == "person"
    assert classifier.calls == [2]


def test_tiny_or_out_of_frame_vehicle_is_unconfirmed():
    refiner = TrackTypeRefiner(FakeClassifier())
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    tracks = [Track(1, "car", (0, 0, 5, 5), 0.9), Track(2, "truck", (-50, -50, -10, -10), 0.9)]
    frames = [records(tracks)]
    refiner.observe(image, tracks, 0.0, 0)
    refiner.apply(frames)
    assert all(track["label"] == "vehicle" and track["type_confidence"] is None for track in frames[0]["tracks"])


def test_vehicle_crop_annotation_overlap():
    assert overlap((0, 0, 1, 1), (0, 0, 1, 1)) == pytest.approx(1)
    assert overlap((0, 0, 0.5, 0.5), (0.5, 0.5, 1, 1)) == 0


def test_completed_track_uses_clearer_observations_for_stable_type():
    classifier = FakeClassifier()
    classifier.threshold = 0.5
    refiner = TrackTypeRefiner(classifier)
    tracks = [Track(8, "truck", (0, 0, 40, 40), 0.8)]
    frames = [records(tracks), records(tracks), records(tracks)]
    refiner.observations = {(0, 8): np.array([0, 0.8, 0, 0.1, 0.1]),
                            (2, 8): np.array([0, 0.05, 0, 0.05, 0.9])}
    refiner.observation_weights = {(0, 8): 0.15, (2, 8): 0.9}
    refiner.apply(frames)
    assert all(frame["tracks"][0]["label"] == "van" for frame in frames)


def test_near_tied_car_and_van_remain_unconfirmed():
    classifier = FakeClassifier()
    classifier.threshold = 0.5
    refiner = TrackTypeRefiner(classifier)
    frames = [records([Track(3, "car", (0, 0, 40, 40), 0.9)])]
    refiner.observations = {(0, 3): np.array([0.01, 0.52, 0.005, 0.005, 0.46])}
    refiner.observation_weights = {(0, 3): 1.0}
    refiner.apply(frames)
    assert frames[0]["tracks"][0]["label"] == "vehicle"
