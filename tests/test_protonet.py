"""Tests for the prototypical classifier on small hand-made examples."""

import numpy as np
import pytest
import torch

from fewshot_eurosat.protonet import compute_prototypes, evaluate_protonet, protonet_predict

# Two classes in 2-D: class 0 around (1, 0), class 1 around (0, 1).
SUPPORT = torch.tensor([[2.0, 0.0], [1.0, 0.2], [0.0, 3.0], [0.1, 1.0]])
SUPPORT_LABELS = torch.tensor([0, 0, 1, 1])


def test_prototypes_are_class_means_without_normalisation():
    prototypes = compute_prototypes(SUPPORT, SUPPORT_LABELS, num_classes=2, l2_normalize=False)
    torch.testing.assert_close(prototypes, torch.tensor([[1.5, 0.1], [0.05, 2.0]]))


def test_normalised_prototypes_average_unit_vectors():
    prototypes = compute_prototypes(
        torch.tensor([[10.0, 0.0], [0.0, 1.0]]), torch.tensor([0, 0]), 1, l2_normalize=True
    )
    torch.testing.assert_close(prototypes, torch.tensor([[0.5, 0.5]]))


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_queries_get_label_of_nearest_prototype(metric):
    queries = torch.tensor([[5.0, 0.5], [0.3, 4.0], [0.9, 0.1]])
    predictions = protonet_predict(SUPPORT, SUPPORT_LABELS, queries, num_classes=2, metric=metric)
    torch.testing.assert_close(predictions, torch.tensor([0, 1, 0]))


def test_evaluate_protonet_accuracy():
    features = torch.cat([SUPPORT, torch.tensor([[3.0, 0.0], [0.0, 2.0], [0.0, 5.0]])])
    labels = torch.tensor([0, 0, 1, 1, 0, 1, 0])  # last query is deliberately "wrong"
    accuracy, predictions = evaluate_protonet(
        features, labels, np.arange(4), np.array([4, 5, 6]), num_classes=2
    )
    assert accuracy == pytest.approx(2 / 3)
    torch.testing.assert_close(predictions, torch.tensor([0, 1, 1]))


def test_unknown_metric_raises():
    with pytest.raises(ValueError):
        protonet_predict(SUPPORT, SUPPORT_LABELS, SUPPORT, 2, metric="manhattan")
