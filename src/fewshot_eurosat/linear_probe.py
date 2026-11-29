"""Linear probe: logistic regression on frozen, L2-normalised embeddings.

This sits between the two main methods. Like ProtoNet it keeps the backbone
frozen and works on cached features; like fine-tuning it *learns* a classifier
(512 x 10 weights + 10 biases) from the support set instead of just averaging.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

# Inverse regularisation strength, chosen on a validation split of the pool
# (see scripts/tune_linear_probe.py), never on the test set.
DEFAULT_C = 10.0


def evaluate_linear_probe(
    features: torch.Tensor,
    labels: torch.Tensor,
    support_idx: np.ndarray,
    test_idx: np.ndarray,
    C: float = DEFAULT_C,
) -> tuple[float, np.ndarray]:
    """Fit on the support embeddings, score on the test embeddings: (accuracy, predictions)."""
    x = normalize(features.numpy())
    y = labels.numpy()
    classifier = LogisticRegression(C=C, max_iter=2000)
    classifier.fit(x[support_idx], y[support_idx])
    predictions = classifier.predict(x[test_idx])
    return float((predictions == y[test_idx]).mean()), predictions
