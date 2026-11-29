"""Tests for the backbone and feature extraction (random weights, no download needed)."""

import torch
from torch.utils.data import TensorDataset

from fewshot_eurosat.features import extract_features
from fewshot_eurosat.models import EMBEDDING_DIM, build_feature_extractor, build_resnet18


def test_feature_extractor_outputs_512_dims_and_is_frozen():
    model = build_feature_extractor(pretrained=False)
    with torch.no_grad():
        out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, EMBEDDING_DIM)
    assert not any(p.requires_grad for p in model.parameters())
    assert not model.training


def test_classifier_head_has_requested_classes():
    model = build_resnet18(num_classes=10, pretrained=False)
    out = model(torch.randn(2, 3, 64, 64))
    assert out.shape == (2, 10)


def test_extract_features_keeps_order_and_labels():
    images = torch.randn(5, 3, 32, 32)
    labels = torch.tensor([3, 1, 4, 1, 5])
    model = build_feature_extractor(pretrained=False)
    features, out_labels = extract_features(
        model, TensorDataset(images, labels), batch_size=2, device=torch.device("cpu")
    )
    assert features.shape == (5, EMBEDDING_DIM)
    torch.testing.assert_close(out_labels, labels)
    with torch.no_grad():
        torch.testing.assert_close(features[2], model(images[2:3])[0])
