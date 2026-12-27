from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from app.vision.learned import FEATURE_COUNT, LearnedEvent

FOLLOW_UP_STEPS = 4
PEAK_RADIUS = 2
CONTEXT_FEATURE_COUNT = FEATURE_COUNT * 5


def confirmation_features(windows: np.ndarray) -> np.ndarray:
    """Describe pre-contact motion, the candidate, and observed follow-up motion."""
    if len(windows) <= FOLLOW_UP_STEPS:
        return np.empty((0, CONTEXT_FEATURE_COUNT), dtype=np.float32)

    before = windows[:-FOLLOW_UP_STEPS]
    after = windows[FOLLOW_UP_STEPS:]
    recent = before[:, -5:, :].mean(axis=1)
    earlier = before[:, :5, :].mean(axis=1)
    current = before[:, -1, :]
    follow_up = after[:, -FOLLOW_UP_STEPS:, :].mean(axis=1)
    return np.concatenate((recent, current, follow_up, current - earlier, follow_up - recent), axis=1)


class IncidentVerifier(nn.Sequential):
    def __init__(self) -> None:
        super().__init__(
            nn.Linear(CONTEXT_FEATURE_COUNT, 32), nn.ReLU(), nn.Dropout(0.25), nn.Linear(32, 1)
        )


def predict_confirmation(model: IncidentVerifier, features: np.ndarray, mean, scale) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        tensor = torch.as_tensor(features, dtype=torch.float32)
        return torch.sigmoid(model((tensor - mean) / scale)).flatten().cpu().numpy()


def confirm_events(
    times: Sequence[float],
    candidate_scores: np.ndarray,
    confirmation_scores: np.ndarray,
    candidate_threshold: float,
    confirmation_threshold: float,
    *,
    cooldown_seconds: float = 2.0,
    quiet_reset_steps: int = 0,
) -> list[LearnedEvent]:
    """Confirm corroborated local peaks after observing the required future samples."""
    expected = max(0, len(times) - FOLLOW_UP_STEPS)
    if len(candidate_scores) != len(times) or len(confirmation_scores) != expected:
        raise ValueError("Candidate scores and confirmation context must match the video timeline.")

    qualifying = (candidate_scores[:expected] >= candidate_threshold) & (
        confirmation_scores >= confirmation_threshold
    )
    strength = np.where(qualifying, confirmation_scores, -np.inf)
    events = []
    cooldown_until = -1.0
    episode_alerted = False
    quiet_steps = 0
    for index in range(expected - PEAK_RADIUS):
        if not qualifying[index]:
            quiet_steps += 1
            if quiet_steps >= quiet_reset_steps:
                episode_alerted = False
            continue
        quiet_steps = 0
        if (quiet_reset_steps and episode_alerted) or times[index] < cooldown_until:
            continue
        if not ((index > 0 and qualifying[index - 1]) or qualifying[index + 1]):
            continue
        start = max(0, index - PEAK_RADIUS)
        local = strength[start:index + PEAK_RADIUS + 1]
        if np.argmax(local) != index - start:
            continue

        verified_at = times[index + FOLLOW_UP_STEPS + PEAK_RADIUS]
        events.append(LearnedEvent(
            float(times[index]), float(verified_at),
            float(min(candidate_scores[index], confirmation_scores[index])),
        ))
        episode_alerted = True
        cooldown_until = times[index] + cooldown_seconds
    return events
