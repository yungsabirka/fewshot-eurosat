"""EuroSAT data loading, the fixed test split and the few-shot sampler.

The experimental protocol used everywhere in this project:

1. Split the 27,000 images ONCE into a test set (20 %, stratified by class) and a
   "pool" (the other 80 %). The test set never changes, so every method and
   every random draw is scored on exactly the same images.
2. For one few-shot run, draw K labelled images per class from the pool
   (the "support set"). Different seeds give different draws; repeating the
   run over many seeds tells us how much the result depends on which K images
   we happened to get.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.datasets import EuroSAT

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data"

CLASSES: tuple[str, ...] = (
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)
NUM_CLASSES = len(CLASSES)

# ResNet18 was trained on ImageNet photos normalised with these statistics,
# so we feed it images normalised the same way.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_IMAGE_SIZE = 224


def load_eurosat(root: str | Path = DATA_ROOT, download: bool = False) -> EuroSAT:
    """Return the raw EuroSAT RGB dataset (PIL images, integer labels 0-9)."""
    dataset = EuroSAT(root=str(root), download=download)
    if tuple(dataset.classes) != CLASSES:
        raise ValueError(f"Unexpected EuroSAT classes: {dataset.classes}")
    return dataset


def make_test_split(
    targets: Sequence[int], test_fraction: float = 0.2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Split image indices into (pool, test), keeping class proportions equal.

    The seed is fixed (0) on purpose: the test set is part of the benchmark,
    not something we re-sample.
    """
    indices = np.arange(len(targets))
    pool_idx, test_idx = train_test_split(
        indices, test_size=test_fraction, stratify=np.asarray(targets), random_state=seed
    )
    return np.sort(pool_idx), np.sort(test_idx)


def sample_support(
    targets: Sequence[int],
    pool_idx: Sequence[int],
    k_shot: int,
    seed: int,
    classes: Sequence[int] | None = None,
) -> np.ndarray:
    """Draw K images per class from the pool: a "N-way K-shot" support set.

    classes: which classes to draw from (default: all 10, a 10-way task).
    Returns K * len(classes) dataset indices, grouped by class in the given order.
    The same seed always returns the same draw.
    """
    if k_shot < 1:
        raise ValueError("k_shot must be >= 1")
    targets = np.asarray(targets)
    pool_idx = np.asarray(pool_idx)
    rng = np.random.default_rng(seed)

    support = []
    for label in range(NUM_CLASSES) if classes is None else classes:
        candidates = pool_idx[targets[pool_idx] == label]
        if len(candidates) < k_shot:
            raise ValueError(f"Class {label} has only {len(candidates)} pool images")
        support.append(rng.choice(candidates, size=k_shot, replace=False))
    return np.concatenate(support)


class RandomRot90:
    """Rotate by a random multiple of 90 degrees.

    A satellite image has no "up": a field rotated by 90 degrees is still a
    field. Unlike arbitrary angles, multiples of 90 degrees need no
    interpolation and create no black corners.
    """

    def __call__(self, image: Image.Image) -> Image.Image:
        k = int(torch.randint(0, 4, ()).item())
        return image.rotate(90 * k) if k else image


def eval_transform(image_size: int = DEFAULT_IMAGE_SIZE) -> transforms.Compose:
    """Deterministic preprocessing: resize 64 px -> image_size, to tensor, normalise."""
    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def train_transform(image_size: int = DEFAULT_IMAGE_SIZE) -> transforms.Compose:
    """Preprocessing plus random flips and 90-degree rotations (data augmentation)."""
    return transforms.Compose(
        [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            RandomRot90(),
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


class EuroSATSubset(Dataset):
    """A subset of EuroSAT (given by indices) with its own transform.

    torch.utils.data.Subset cannot change the transform, but we need different
    ones for the support set (augmented) and the test set (plain).
    """

    def __init__(
        self, base: EuroSAT, indices: Sequence[int], transform=None, in_memory: bool = False
    ) -> None:
        self.base = base
        self.indices = np.asarray(indices)
        self.transform = transform
        # A support set has at most a few hundred images: reading them from disk
        # once, instead of at every training step, makes fine-tuning much faster.
        self._cache = [base[int(i)] for i in self.indices] if in_memory else None

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        if self._cache is not None:
            image, label = self._cache[i]
        else:
            image, label = self.base[int(self.indices[i])]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def make_validation_split(
    targets: Sequence[int], pool_idx: Sequence[int], val_size: int = 2000, seed: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Split the pool into (support_pool, validation) for choosing hyperparameters.

    Hyperparameters (learning rate, regularisation, ...) must never be chosen by
    looking at test accuracy, otherwise the test score is optimistically biased.
    We tune on validation images taken from the pool, and sample support sets
    from the rest of the pool.
    """
    pool_idx = np.asarray(pool_idx)
    support_pool, val_idx = train_test_split(
        pool_idx, test_size=val_size, stratify=np.asarray(targets)[pool_idx], random_state=seed
    )
    return np.sort(support_pool), np.sort(val_idx)
