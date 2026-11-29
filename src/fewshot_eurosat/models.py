"""The pretrained ResNet18 backbone.

A "backbone" is the part of a network that turns an image into a feature
vector (an "embedding"). ResNet18 ends with a fully connected layer that maps
512 features to the 1,000 ImageNet classes; we drop or replace that layer.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet, ResNet18_Weights, resnet18

EMBEDDING_DIM = 512


def get_device() -> torch.device:
    """Use the GPU when available, otherwise the CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_resnet18(num_classes: int | None = None, pretrained: bool = True) -> ResNet:
    """ResNet18 with ImageNet weights and a new last layer.

    num_classes=None: the last layer becomes the identity, so the model
        outputs a 512-dimensional embedding per image (used by ProtoNet).
    num_classes=10: the last layer is a fresh, randomly initialised
        512 -> 10 linear layer (used by fine-tuning).
    """
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Identity() if num_classes is None else nn.Linear(EMBEDDING_DIM, num_classes)
    return model


def build_feature_extractor(pretrained: bool = True) -> ResNet:
    """Frozen ResNet18 in eval mode that maps (B, 3, H, W) images to (B, 512) embeddings."""
    model = build_resnet18(num_classes=None, pretrained=pretrained)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model
