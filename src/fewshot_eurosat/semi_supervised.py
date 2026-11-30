"""Use unlabelled images to improve few-shot classifiers.

Two methods, both working on cached embeddings:

- Soft k-means refinement of the prototypes (Ren et al., 2018,
  "Meta-Learning for Semi-Supervised Few-Shot Classification"): every
  unlabelled embedding is softly assigned to the prototypes, and each
  prototype is re-computed as a weighted mean of its labelled embeddings and
  the unlabelled ones. Repeating this moves prototypes towards the centres of
  the clusters formed by the unlabelled data.
- Pseudo-labelling (self-training) for the linear probe: label the unlabelled
  images with the current model, keep the most confident ones per class, and
  retrain on labelled + pseudo-labelled images.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from fewshot_eurosat.linear_probe import DEFAULT_C
from fewshot_eurosat.protonet import compute_prototypes, prototype_logits


def soft_kmeans_prototypes(
    support_features: torch.Tensor,
    support_labels: torch.Tensor,
    unlabelled_features: torch.Tensor,
    num_classes: int,
    n_iter: int = 10,
    temperature: float = 0.02,
    unlabelled_weight: float = 0.05,
) -> torch.Tensor:
    """Refine class prototypes with unlabelled embeddings; returns (num_classes, D).

    temperature: how fast an unlabelled image's weight for a class falls off
        with its squared distance to that prototype (smaller = closer to a hard
        assignment to the nearest prototype).
    unlabelled_weight: scales the total influence of unlabelled images
        relative to the labelled ones (each unlabelled image counts 0.05 of a
        labelled one by default; there are about 2,000 per class).
    Defaults were chosen on the validation split (scripts/tune_semi_supervised.py).
    """
    support = F.normalize(support_features, dim=1)
    unlabelled = F.normalize(unlabelled_features, dim=1)
    one_hot = F.one_hot(support_labels, num_classes).to(support.dtype)  # (S, C)

    prototypes = compute_prototypes(support_features, support_labels, num_classes)
    for _ in range(n_iter):
        # Soft assignment: softmax over classes of -distance^2 / temperature.
        weights = torch.softmax(prototype_logits(unlabelled, prototypes) / temperature, dim=1)
        weights = unlabelled_weight * weights  # (U, C)
        numerator = one_hot.T @ support + weights.T @ unlabelled  # (C, D)
        denominator = one_hot.sum(0) + weights.sum(0)  # (C,)
        prototypes = numerator / denominator.unsqueeze(1)
    return prototypes


def evaluate_soft_kmeans(
    features: torch.Tensor,
    labels: torch.Tensor,
    support_idx: np.ndarray,
    unlabelled_idx: np.ndarray,
    test_idx: np.ndarray,
    num_classes: int,
    **kwargs,
) -> tuple[float, torch.Tensor]:
    """ProtoNet with soft k-means prototypes, scored on test_idx: (accuracy, predictions)."""
    prototypes = soft_kmeans_prototypes(
        features[torch.as_tensor(support_idx)],
        labels[torch.as_tensor(support_idx)],
        features[torch.as_tensor(unlabelled_idx)],
        num_classes,
        **kwargs,
    )
    predictions = prototype_logits(features[torch.as_tensor(test_idx)], prototypes).argmax(dim=1)
    accuracy = (predictions == labels[torch.as_tensor(test_idx)]).float().mean().item()
    return accuracy, predictions


@dataclass
class PseudoLabelResult:
    accuracy: float
    predictions: np.ndarray
    # For each round: (number of pseudo-labels, fraction of them that are correct).
    rounds: list[tuple[int, float]] = field(default_factory=list)


def evaluate_pseudo_labelling(
    features: torch.Tensor,
    labels: torch.Tensor,
    support_idx: np.ndarray,
    unlabelled_idx: np.ndarray,
    test_idx: np.ndarray,
    per_class_schedule: Sequence[int] = (50, 100, 200, 400),  # chosen on validation
    C: float = DEFAULT_C,
) -> PseudoLabelResult:
    """Self-training of the linear probe with the most confident pseudo-labels.

    Round r keeps the per_class_schedule[r] most confident unlabelled images
    for every class (the same number per class, so no class can take over),
    then retrains on labelled + pseudo-labelled images. True labels of the
    unlabelled images are used ONLY to report how many pseudo-labels are right.
    """
    x = normalize(features.numpy())
    y = labels.numpy()
    support_idx = np.asarray(support_idx)
    unlabelled_idx = np.asarray(unlabelled_idx)
    num_classes = int(y[support_idx].max()) + 1

    classifier = LogisticRegression(C=C, max_iter=2000).fit(x[support_idx], y[support_idx])
    rounds = []
    for per_class in per_class_schedule:
        probabilities = classifier.predict_proba(x[unlabelled_idx])  # (U, C)
        guessed = probabilities.argmax(axis=1)
        confidence = probabilities.max(axis=1)
        chosen, chosen_labels = [], []
        for label in range(num_classes):
            candidates = np.flatnonzero(guessed == label)
            best = candidates[np.argsort(-confidence[candidates])[:per_class]]
            chosen.append(unlabelled_idx[best])
            chosen_labels.append(np.full(len(best), label))
        chosen = np.concatenate(chosen)
        chosen_labels = np.concatenate(chosen_labels)
        rounds.append((len(chosen), float((y[chosen] == chosen_labels).mean())))

        train_x = np.concatenate([x[support_idx], x[chosen]])
        train_y = np.concatenate([y[support_idx], chosen_labels])
        classifier = LogisticRegression(C=C, max_iter=2000).fit(train_x, train_y)

    predictions = classifier.predict(x[test_idx])
    return PseudoLabelResult(float((predictions == y[test_idx]).mean()), predictions, rounds)
