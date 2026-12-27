import pytest

from app.vision.frame_clock import FrameClock


def test_irregular_frame_timestamps_are_preserved():
    clock = FrameClock(15)
    times = [clock.time(value) for value in (100, 167, 234, 367, 401)]
    assert times == pytest.approx([0, 0.067, 0.134, 0.267, 0.301])


def test_missing_or_repeated_timestamps_use_monotonic_fallback():
    clock = FrameClock(10)
    assert [clock.time(value) for value in (0, 0, float("nan"), 300, 400)] == pytest.approx([0, 0.1, 0.2, 0.3, 0.4])
