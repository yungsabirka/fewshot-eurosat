"""Full fine-tuning of an ImageNet ResNet18 on a few-shot support set.

Every weight of the network is updated, starting from the ImageNet values.
To limit overfitting on 10 to 100 images we use:
- data augmentation (flips and 90-degree rotations),
- a smaller learning rate for the pretrained backbone than for the new head,
- weight decay and a short, fixed training budget,
- frozen BatchNorm statistics (see `freeze_batchnorm`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.datasets import EuroSAT

from fewshot_eurosat.data import (
    DEFAULT_IMAGE_SIZE,
    NUM_CLASSES,
    EuroSATSubset,
    eval_transform,
    train_transform,
)
from fewshot_eurosat.features import DIHEDRAL_VIEWS, dihedral_view
from fewshot_eurosat.models import build_resnet18, get_device


@dataclass
class FinetuneConfig:
    steps: int = 100  # optimisation steps, the same for every K
    batch_size: int = 32
    lr_head: float = 1e-3
    lr_backbone: float = 1e-5  # chosen on the validation split, see scripts/tune_finetune.py
    weight_decay: float = 1e-4
    image_size: int = DEFAULT_IMAGE_SIZE
    freeze_bn: bool = True
    use_amp: bool = True  # mixed precision: faster on RTX GPUs, same accuracy
    pretrained: bool = True  # False only in unit tests


def freeze_batchnorm(model: nn.Module) -> None:
    """Put BatchNorm layers in eval mode so they keep the ImageNet statistics.

    In train mode BatchNorm normalises with the mean/variance of the current
    batch and updates its running averages. With a batch of 10 images (K=1)
    those estimates are very noisy, and the running averages drift away from
    what the pretrained weights expect. Must be called after `model.train()`.
    """
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def _infinite(loader: DataLoader):
    while True:
        yield from loader


def finetune_resnet18(
    base: EuroSAT,
    support_idx: np.ndarray,
    config: FinetuneConfig | None = None,
    seed: int = 0,
    device: torch.device | None = None,
) -> nn.Module:
    """Fine-tune a fresh ImageNet ResNet18 on the support images and return it."""
    config = config or FinetuneConfig()
    device = device or get_device()
    torch.manual_seed(seed)  # same seed -> same head initialisation and augmentations

    model = build_resnet18(num_classes=NUM_CLASSES, pretrained=config.pretrained).to(device)
    support = EuroSATSubset(base, support_idx, train_transform(config.image_size), in_memory=True)
    loader = DataLoader(
        support,
        batch_size=min(config.batch_size, len(support)),
        shuffle=True,
        drop_last=True,
    )

    # Two parameter groups: the new head learns 100x faster than the pretrained body.
    head_params = list(model.fc.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": config.lr_backbone},
            {"params": head_params, "lr": config.lr_head},
        ],
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.steps)
    scaler = torch.amp.GradScaler(device.type, enabled=config.use_amp and device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    if config.freeze_bn:
        freeze_batchnorm(model)

    batches = _infinite(loader)
    for _ in range(config.steps):
        images, labels = next(batches)
        images, labels = images.to(device), labels.to(device)

        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            loss = loss_fn(model(images), labels)  # 1. forward pass and loss

        optimizer.zero_grad(set_to_none=True)  # 2. clear old gradients
        scaler.scale(loss).backward()  # 3. backpropagation
        scaler.step(optimizer)  # 4. update weights
        scaler.update()
        scheduler.step()  # 5. lower the learning rate a little

    return model.eval()


def make_eval_loader(
    base: EuroSAT,
    eval_idx: np.ndarray,
    image_size: int = DEFAULT_IMAGE_SIZE,
    batch_size: int = 256,
    num_workers: int = 4,
) -> DataLoader:
    """DataLoader over the evaluation images, meant to be built once and reused.

    Starting worker processes is slow on Windows (several seconds), so the
    experiment runner keeps one loader with persistent workers for all runs.
    """
    return DataLoader(
        EuroSATSubset(base, eval_idx, eval_transform(image_size)),
        batch_size=batch_size,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        pin_memory=False,  # see the note in features.extract_features
    )


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return (predictions, labels) of a classifier over every batch of a loader."""
    device = device or get_device()
    model = model.to(device).eval()
    all_predictions, all_labels = [], []
    for images, labels in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = model(images.to(device))
        all_predictions.append(logits.argmax(dim=1).cpu())
        all_labels.append(torch.as_tensor(labels))
    return torch.cat(all_predictions).numpy(), torch.cat(all_labels).numpy()


def evaluate_finetune(
    base: EuroSAT,
    support_idx: np.ndarray,
    eval_loader: DataLoader,
    config: FinetuneConfig | None = None,
    seed: int = 0,
) -> tuple[float, np.ndarray]:
    """Fine-tune on the support set and score on the eval loader: (accuracy, predictions)."""
    model = finetune_resnet18(base, support_idx, config, seed)
    predictions, labels = predict(model, eval_loader)
    return float((predictions == labels).mean()), predictions


@torch.no_grad()
def predict_with_tta(
    model: nn.Module, loader: DataLoader, device: torch.device | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Test-time augmentation: average class probabilities over the 8 rotations/flips.

    Returns (plain predictions, TTA predictions, labels) from the same model, so
    the two can be compared image by image.
    """
    device = device or get_device()
    model = model.to(device).eval()
    plain, tta, all_labels = [], [], []
    for images, labels in loader:
        images = images.to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            probabilities = [
                torch.softmax(model(dihedral_view(images, k, flip)).float(), dim=1)
                for k, flip in DIHEDRAL_VIEWS
            ]
        plain.append(probabilities[0].argmax(dim=1).cpu())  # view 0 = the original image
        tta.append(torch.stack(probabilities).mean(dim=0).argmax(dim=1).cpu())
        all_labels.append(torch.as_tensor(labels))
    return torch.cat(plain).numpy(), torch.cat(tta).numpy(), torch.cat(all_labels).numpy()
