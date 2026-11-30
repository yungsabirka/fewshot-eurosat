"""Compute embeddings for every EuroSAT image once and cache them on disk.

A frozen backbone gives the same embedding for an image every time, so there is
no reason to run the network again for each few-shot draw. After one pass over
the 27,000 images, every ProtoNet or linear-probe run is pure matrix maths on a
(27000, 512) tensor and takes milliseconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from fewshot_eurosat.data import (
    DEFAULT_IMAGE_SIZE,
    PROJECT_ROOT,
    EuroSATSubset,
    eval_transform,
    load_eurosat,
)
from fewshot_eurosat.models import build_feature_extractor, get_device

CACHE_DIR = PROJECT_ROOT / "cache"


@dataclass
class FeatureBank:
    """Embeddings for all images, row i belongs to dataset index i."""

    features: torch.Tensor  # (N, D) float32
    labels: torch.Tensor  # (N,) int64
    backbone: str


@torch.no_grad()
def extract_features(
    model: nn.Module,
    dataset: Dataset,
    batch_size: int = 256,
    num_workers: int = 0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the model over a dataset and return (features, labels) on the CPU."""
    device = device or get_device()
    model = model.to(device).eval()
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,  # keep dataset order so row i == image i
        num_workers=num_workers,
        # pin_memory is off: on Windows it intermittently fails with
        # "CUDA error: resource already mapped", and the speed gain here is small.
        pin_memory=False,
    )
    all_features, all_labels = [], []
    for images, labels in tqdm(loader, desc="Embedding", unit="batch"):
        features = model(images.to(device))
        all_features.append(features.float().cpu())
        all_labels.append(torch.as_tensor(labels))
    return torch.cat(all_features), torch.cat(all_labels).long()


def cache_path(backbone: str, image_size: int) -> Path:
    return CACHE_DIR / f"{backbone}_{image_size}px.pt"


def load_or_compute_resnet18_features(
    image_size: int = DEFAULT_IMAGE_SIZE,
    num_workers: int = 4,
    recompute: bool = False,
) -> FeatureBank:
    """Return ResNet18 embeddings of all 27,000 images, computing them only once."""
    path = cache_path("resnet18", image_size)
    if path.exists() and not recompute:
        saved = torch.load(path)
        return FeatureBank(saved["features"], saved["labels"], saved["backbone"])

    dataset = load_eurosat()
    full = EuroSATSubset(dataset, range(len(dataset)), eval_transform(image_size))
    features, labels = extract_features(build_feature_extractor(), full, num_workers=num_workers)

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"features": features, "labels": labels, "backbone": "resnet18"}, path)
    return FeatureBank(features, labels, "resnet18")


# The 8 symmetries of a square (the "dihedral group"): 4 rotations, each with
# and without a mirror flip. A satellite image has no natural "up", so all 8
# versions show the same place.
DIHEDRAL_VIEWS: tuple[tuple[int, bool], ...] = tuple(
    (quarter_turns, flip) for flip in (False, True) for quarter_turns in range(4)
)


def dihedral_view(images: torch.Tensor, quarter_turns: int, flip: bool) -> torch.Tensor:
    """Rotate a (B, C, H, W) batch by quarter_turns x 90 degrees, then optionally mirror it."""
    images = torch.rot90(images, k=quarter_turns, dims=(2, 3))
    return torch.flip(images, dims=(3,)) if flip else images


@torch.no_grad()
def extract_dihedral_features(
    model: nn.Module,
    dataset: Dataset,
    batch_size: int = 128,
    num_workers: int = 0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Like extract_features, but each embedding is the mean over the 8 dihedral views.

    The result is the same for an image and any rotated or mirrored copy of it,
    because both have the same set of 8 views.
    """
    device = device or get_device()
    model = model.to(device).eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    all_features, all_labels = [], []
    for images, labels in tqdm(loader, desc="Embedding 8 views", unit="batch"):
        images = images.to(device)
        views = [model(dihedral_view(images, k, flip)).float() for k, flip in DIHEDRAL_VIEWS]
        all_features.append(torch.stack(views).mean(dim=0).cpu())
        all_labels.append(torch.as_tensor(labels))
    return torch.cat(all_features), torch.cat(all_labels).long()


def load_or_compute_resnet18_dihedral_features(
    image_size: int = DEFAULT_IMAGE_SIZE,
    num_workers: int = 4,
    recompute: bool = False,
) -> FeatureBank:
    """ResNet18 embeddings averaged over 8 rotations/flips, for all 27,000 images, cached."""
    path = cache_path("resnet18_dihedral", image_size)
    if path.exists() and not recompute:
        saved = torch.load(path)
        return FeatureBank(saved["features"], saved["labels"], saved["backbone"])

    dataset = load_eurosat()
    full = EuroSATSubset(dataset, range(len(dataset)), eval_transform(image_size))
    features, labels = extract_dihedral_features(
        build_feature_extractor(), full, num_workers=num_workers
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"features": features, "labels": labels, "backbone": "resnet18-dihedral"}, path)
    return FeatureBank(features, labels, "resnet18-dihedral")
