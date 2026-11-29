"""Smoke tests for fine-tuning and the linear probe (tiny fake data, CPU, random weights)."""

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from fewshot_eurosat.data import NUM_CLASSES
from fewshot_eurosat.finetune import (
    FinetuneConfig,
    finetune_resnet18,
    freeze_batchnorm,
    make_eval_loader,
    predict,
)
from fewshot_eurosat.linear_probe import evaluate_linear_probe
from fewshot_eurosat.models import build_resnet18

CPU = torch.device("cpu")


def fake_base(images_per_class: int = 2) -> list[tuple[Image.Image, int]]:
    """Stands in for torchvision's EuroSAT: a list of (PIL image, label)."""
    rng = np.random.default_rng(0)
    return [
        (Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)), label)
        for label in range(NUM_CLASSES)
        for _ in range(images_per_class)
    ]


def test_freeze_batchnorm_keeps_other_layers_training():
    model = build_resnet18(num_classes=NUM_CLASSES, pretrained=False).train()
    freeze_batchnorm(model)
    assert all(not m.training for m in model.modules() if isinstance(m, nn.BatchNorm2d))
    assert model.fc.training


def test_finetune_runs_and_updates_weights():
    base = fake_base()
    config = FinetuneConfig(steps=2, batch_size=4, image_size=32, pretrained=False)
    torch.manual_seed(0)
    initial_head = build_resnet18(num_classes=NUM_CLASSES, pretrained=False).fc.weight.clone()
    model = finetune_resnet18(base, np.arange(len(base)), config, seed=0, device=CPU)
    assert not model.training
    assert not torch.allclose(model.fc.weight.cpu(), initial_head)

    loader = make_eval_loader(base, np.arange(len(base)), image_size=32, num_workers=0)
    predictions, labels = predict(model, loader, device=CPU)
    assert predictions.shape == labels.shape == (len(base),)


def test_linear_probe_separable_data_is_perfect():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(NUM_CLASSES, 16)) * 10
    labels = np.repeat(np.arange(NUM_CLASSES), 6)
    features = centers[labels] + rng.normal(size=(len(labels), 16))
    support = np.arange(0, len(labels), 2)
    test = np.arange(1, len(labels), 2)
    accuracy, predictions = evaluate_linear_probe(
        torch.tensor(features, dtype=torch.float32), torch.tensor(labels), support, test
    )
    assert accuracy == pytest.approx(1.0)
    assert predictions.shape == (len(test),)
