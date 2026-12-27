"""Use decoded presentation times, with a monotonic fallback when a decoder lacks timestamps."""

from math import isfinite


class FrameClock:
    def __init__(self, fps: float) -> None:
        self.interval = 1 / fps
        self.origin = None
        self.previous = None

    def time(self, position_ms: float) -> float:
        valid = isfinite(position_ms) and position_ms >= 0
        if self.previous is None:
            self.origin = position_ms if valid else 0.0
            self.previous = 0.0
            return 0.0
        seconds = (position_ms - self.origin) / 1000 if valid else -1.0
        if seconds <= self.previous:
            seconds = self.previous + self.interval
        self.previous = seconds
        return seconds
