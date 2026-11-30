"""Tests for soft k-means prototypes and pseudo-labelling on synthetic clusters."""

import numpy as np
import torch
import torch.nn.functional as F

from fewshot_eurosat.protonet import compute_prototypes
from fewshot_eurosat.semi_supervised import evaluate_pseudo_labelling, soft_kmeans_prototypes

NUM_CLASSES = 3


def clusters(per_class: int = 50, noise: float = 0.15, seed: int = 0):
    """Three well-separated clusters on the unit sphere in 3-D."""
    rng = np.random.default_rng(seed)
    centres = np.eye(NUM_CLASSES)
    labels = np.repeat(np.arange(NUM_CLASSES), per_class)
    points = centres[labels] + noise * rng.normal(size=(len(labels), NUM_CLASSES))
    return torch.tensor(points, dtype=torch.float32), torch.tensor(labels)


def test_zero_unlabelled_weight_gives_plain_prototypes():
    features, labels = clusters()
    support = torch.tensor([0, 50, 100])
    plain = compute_prototypes(features[support], labels[support], NUM_CLASSES)
    refined = soft_kmeans_prototypes(
        features[support], labels[support], features, NUM_CLASSES, unlabelled_weight=0.0
    )
    torch.testing.assert_close(refined, plain)


def test_soft_kmeans_moves_a_biased_prototype_towards_its_centre():
    features, labels = clusters()
    # Class 0's only labelled point sits far off its cluster centre.
    support_features = torch.tensor([[0.6, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    support_labels = torch.tensor([0, 1, 2])
    centre = F.normalize(torch.tensor([[1.0, 0.0, 0.0]]), dim=1)[0]

    before = F.normalize(support_features[0], dim=0)
    after = soft_kmeans_prototypes(support_features, support_labels, features, NUM_CLASSES)[0]
    assert torch.dist(F.normalize(after, dim=0), centre) < torch.dist(before, centre)


def test_pseudo_labelling_reports_each_round():
    features, labels = clusters()
    support = np.array([0, 50, 100])
    unlabelled = np.setdiff1d(np.arange(150), support)
    result = evaluate_pseudo_labelling(
        features, labels, support, unlabelled, unlabelled, per_class_schedule=(5, 10)
    )
    assert [count for count, _ in result.rounds] == [15, 30]  # per class x 3 classes
    assert all(0.0 <= correct <= 1.0 for _, correct in result.rounds)
    assert result.accuracy > 0.9  # well-separated clusters
