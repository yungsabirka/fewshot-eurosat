"""Tests for the 8-view (rotation/flip) averaged embeddings and TTA."""

import numpy as np
import torch
from torch.utils.data import TensorDataset

from fewshot_eurosat.features import DIHEDRAL_VIEWS, dihedral_view, extract_dihedral_features
from fewshot_eurosat.finetune import predict_with_tta
from fewshot_eurosat.models import build_feature_extractor, build_resnet18

CPU = torch.device("cpu")


def test_eight_distinct_views():
    image = torch.arange(16.0).reshape(1, 1, 4, 4)
    views = {tuple(dihedral_view(image, k, flip).flatten().tolist()) for k, flip in DIHEDRAL_VIEWS}
    assert len(DIHEDRAL_VIEWS) == 8 and len(views) == 8


def test_averaged_embedding_ignores_rotation_and_flip():
    torch.manual_seed(0)
    image = torch.randn(1, 3, 32, 32)
    turned = torch.flip(torch.rot90(image, k=1, dims=(2, 3)), dims=(3,))
    dataset = TensorDataset(torch.cat([image, turned]), torch.tensor([0, 0]))
    model = build_feature_extractor(pretrained=False)
    features, _ = extract_dihedral_features(model, dataset, batch_size=2, device=CPU)
    torch.testing.assert_close(features[0], features[1], rtol=1e-4, atol=1e-5)

    plain = model(torch.cat([image, turned])).detach()
    assert not torch.allclose(plain[0], plain[1], rtol=1e-4, atol=1e-5)


def test_predict_with_tta_shapes():
    model = build_resnet18(num_classes=10, pretrained=False)
    loader = torch.utils.data.DataLoader(
        TensorDataset(torch.randn(4, 3, 32, 32), torch.tensor([1, 2, 3, 4])), batch_size=2
    )
    plain, tta, labels = predict_with_tta(model, loader, device=CPU)
    assert plain.shape == tta.shape == labels.shape == (4,)
    np.testing.assert_array_equal(labels, [1, 2, 3, 4])
