"""Prototypical classifier on top of frozen embeddings.

Idea (Snell et al., 2017, "Prototypical Networks for Few-shot Learning"):
represent each class by the mean of its support embeddings (the "prototype")
and give a query image the label of the nearest prototype.

The original paper also *trains* the encoder episodically on many other
classes. We have only the 10 EuroSAT classes and all of them are test classes,
so we keep the ImageNet encoder frozen. This training-free variant is often
called "SimpleShot" (Wang et al., 2019) and is a strong few-shot baseline.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F

Metric = Literal["euclidean", "cosine"]


def compute_prototypes(
    support_features: torch.Tensor,
    support_labels: torch.Tensor,
    num_classes: int,
    l2_normalize: bool = True,
) -> torch.Tensor:
    """Average the support embeddings of each class: returns (num_classes, D).

    With l2_normalize=True each embedding is scaled to length 1 first, so every
    support image has the same weight in the average regardless of how
    "strongly" the network responded to it.
    """
    if l2_normalize:
        support_features = F.normalize(support_features, dim=1)
    prototypes = torch.zeros(num_classes, support_features.shape[1], dtype=support_features.dtype)
    counts = torch.bincount(support_labels, minlength=num_classes).clamp(min=1)
    prototypes.index_add_(0, support_labels, support_features)
    return prototypes / counts.unsqueeze(1).to(prototypes.dtype)


def prototype_logits(
    query_features: torch.Tensor,
    prototypes: torch.Tensor,
    metric: Metric = "euclidean",
    l2_normalize: bool = True,
) -> torch.Tensor:
    """Score every query against every prototype: returns (num_queries, num_classes).

    Higher is better: negative squared Euclidean distance, or cosine similarity.
    A softmax over these scores gives class probabilities, exactly as in the
    ProtoNet paper.
    """
    if l2_normalize:
        query_features = F.normalize(query_features, dim=1)
    if metric == "euclidean":
        return -torch.cdist(query_features, prototypes).pow(2)
    if metric == "cosine":
        return F.normalize(query_features, dim=1) @ F.normalize(prototypes, dim=1).T
    raise ValueError(f"Unknown metric: {metric}")


def protonet_predict(
    support_features: torch.Tensor,
    support_labels: torch.Tensor,
    query_features: torch.Tensor,
    num_classes: int,
    metric: Metric = "euclidean",
    l2_normalize: bool = True,
) -> torch.Tensor:
    """Predicted label for each query: the class of the nearest prototype."""
    prototypes = compute_prototypes(support_features, support_labels, num_classes, l2_normalize)
    return prototype_logits(query_features, prototypes, metric, l2_normalize).argmax(dim=1)


def evaluate_protonet(
    features: torch.Tensor,
    labels: torch.Tensor,
    support_idx: np.ndarray,
    test_idx: np.ndarray,
    num_classes: int,
    metric: Metric = "euclidean",
    l2_normalize: bool = True,
) -> tuple[float, torch.Tensor]:
    """Run one few-shot episode on cached features: returns (accuracy, predictions)."""
    support_idx = torch.as_tensor(support_idx)
    test_idx = torch.as_tensor(test_idx)
    predictions = protonet_predict(
        features[support_idx],
        labels[support_idx],
        features[test_idx],
        num_classes,
        metric,
        l2_normalize,
    )
    accuracy = (predictions == labels[test_idx]).float().mean().item()
    return accuracy, predictions
