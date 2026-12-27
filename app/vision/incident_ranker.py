"""Features and model for ranking possible collision onset times."""

import numpy as np
from torch import nn


class ContactRanker(nn.Sequential):
    def __init__(self, features: int):
        super().__init__(nn.Linear(features, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.25),
                         nn.Linear(128, 48), nn.ReLU(), nn.Dropout(0.15), nn.Linear(48, 1))


def ranker_features(candidate_features, verifier_features, candidate_scores, verification_scores, visual):
    """Represent onset changes against up to five seconds of preceding evidence."""
    count = len(verifier_features)
    if not count:
        return np.empty((0, candidate_features.shape[1] + verifier_features.shape[1] + 14), dtype=np.float32)
    evidence = np.column_stack((candidate_scores[:count], verification_scores, visual[:count])).astype(np.float32)
    history = []
    for index, current in enumerate(evidence):
        previous = evidence[max(0, index - 25):index] if index else evidence[:1]
        recent = evidence[max(0, index - 5):index] if index else evidence[:1]
        history.append(np.concatenate((current - previous.mean(0), current - recent.mean(0), current - previous.max(0))))
    return np.column_stack((candidate_features[:count], verifier_features, evidence[:, :2], np.asarray(history))).astype(np.float32)
