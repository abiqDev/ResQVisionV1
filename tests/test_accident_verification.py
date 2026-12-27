import pytest

from app.vision.verification import AccidentVerifier, Track


def track(track_id, x, y=0, *, label="car"):
    return Track(track_id, label, (x, y, x + 30, y + 30), 0.85)


def run_scene(scene):
    verifier = AccidentVerifier()
    events = []
    for frame_index in range(36):
        events.extend(verifier.update(frame_index / 10, scene(frame_index)))
    return verifier, events


@pytest.mark.parametrize("other_label", ["car", "person"])
def test_contact_then_stop_is_verified_once(other_label):
    verifier, events = run_scene(
        lambda frame: [track(1, 20 + 10 * min(frame, 5)), track(2, 90, label=other_label)]
    )

    assert verifier.candidate_count == 1
    assert len(events) == 1
    assert events[0].track_ids == (1, 2)
    assert events[0].contact_time == 0.5
    assert events[0].verification_time > events[0].contact_time + 0.6
    assert events[0].confidence == 0.85


def test_braking_without_contact_is_rejected():
    verifier, events = run_scene(
        lambda frame: [track(1, 20 + 10 * min(frame, 4)), track(2, 120)]
    )

    assert verifier.candidate_count == 0
    assert events == []


def test_visual_overlap_without_stop_is_rejected():
    verifier, events = run_scene(lambda frame: [track(1, 20 + 10 * frame), track(2, 90)])

    assert verifier.candidate_count > 0
    assert events == []


def test_lost_track_does_not_count_as_stationary():
    def scene(frame):
        parked = [track(2, 90)]
        if frame <= 5:
            return [track(1, 20 + frame * 10), *parked]
        return parked

    verifier, events = run_scene(scene)

    assert verifier.candidate_count == 1
    assert events == []


def test_two_pedestrians_are_excluded():
    verifier, events = run_scene(lambda frame: [
        track(1, 20 + 10 * min(frame, 5), label="person"), track(2, 90, label="person")
    ])

    assert verifier.candidate_count == 0
    assert events == []
