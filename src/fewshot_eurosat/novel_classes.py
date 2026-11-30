"""Few-shot learning on classes the network was never trained on.

The 10 EuroSAT classes are split into two groups of 5. The ResNet18 body is
trained on one group ("base" classes) and ProtoNet is then tested on the other
group ("novel" classes), whose images the training never sees. This is the
standard few-shot benchmark protocol (base/novel class split).

Two ways to train the body on the base classes:
- supervised: ordinary 5-class classification with all base images, then the
  head is thrown away and the body is kept as the embedding network;
- episodic (Snell et al., 2017): thousands of small "prototype games" on the
  base classes; the loss pushes each query image towards its own prototype.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Sampler
from torchvision.datasets import EuroSAT

from fewshot_eurosat.data import (
    DEFAULT_IMAGE_SIZE,
    EuroSATSubset,
    eval_transform,
    sample_support,
    train_transform,
)
from fewshot_eurosat.features import extract_features
from fewshot_eurosat.models import build_resnet18, get_device
from fewshot_eurosat.protonet import compute_prototypes, prototype_logits

# Alternating split so that each group mixes easy and hard classes.
CLASS_GROUPS: dict[str, tuple[int, ...]] = {
    "A": (0, 2, 4, 6, 8),  # AnnualCrop, HerbaceousVegetation, Industrial, PermanentCrop, River
    "B": (1, 3, 5, 7, 9),  # Forest, Highway, Pasture, Residential, SeaLake
}


@dataclass
class BaseTrainingConfig:
    epochs: int = 2  # supervised: passes over all base images
    episodes: int = 400  # episodic: number of prototype games
    batch_size: int = 64
    k_shot: int = 5  # episodic: labelled images per class in each game
    n_query: int = 10  # episodic: images to classify per class in each game
    lr_head: float = 1e-3
    lr_body: float = 1e-4
    weight_decay: float = 1e-4
    scale: float = 10.0  # episodic: sharpness of the softmax over distances
    image_size: int = DEFAULT_IMAGE_SIZE
    num_workers: int = 4
    use_amp: bool = True
    pretrained: bool = True  # False only in unit tests


class EpisodeSampler(Sampler[list[int]]):
    """Yields one episode at a time: for each class, k_shot + n_query positions.

    Positions refer to the dataset the sampler is used with, and are grouped by
    class: [class 0 support..., class 0 queries..., class 1 support..., ...].
    """

    def __init__(
        self,
        positions_by_class: Sequence[np.ndarray],
        k_shot: int,
        n_query: int,
        episodes: int,
        seed: int = 0,
    ) -> None:
        self.positions_by_class = [np.asarray(p) for p in positions_by_class]
        self.k_shot, self.n_query, self.episodes = k_shot, n_query, episodes
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.episodes

    def __iter__(self) -> Iterator[list[int]]:
        per_class = self.k_shot + self.n_query
        for _ in range(self.episodes):
            batch: list[int] = []
            for positions in self.positions_by_class:
                batch.extend(self.rng.choice(positions, size=per_class, replace=False).tolist())
            yield batch


def prototypical_loss(
    embeddings: torch.Tensor, n_way: int, k_shot: int, n_query: int, scale: float = 10.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """ProtoNet training loss for one episode laid out as EpisodeSampler yields it.

    Prototypes are the mean of each class's k_shot support embeddings; each
    query is scored by -scale * squared distance to every prototype (on
    L2-normalised embeddings) and the loss is cross-entropy against its class.
    Returns (loss, accuracy on the queries).
    """
    embeddings = F.normalize(embeddings.float(), dim=1)
    episode = embeddings.view(n_way, k_shot + n_query, -1)
    support, query = episode[:, :k_shot], episode[:, k_shot:]
    prototypes = support.mean(dim=1)  # (n_way, D)
    query = query.reshape(n_way * n_query, -1)
    logits = -scale * torch.cdist(query, prototypes).pow(2)
    targets = torch.arange(n_way, device=embeddings.device).repeat_interleave(n_query)
    loss = F.cross_entropy(logits, targets)
    accuracy = (logits.argmax(dim=1) == targets).float().mean()
    return loss, accuracy


def _optimizer(model: nn.Module, config: BaseTrainingConfig, steps: int):
    head_ids = {id(p) for p in model.fc.parameters()}
    head = [p for p in model.parameters() if id(p) in head_ids]
    body = [p for p in model.parameters() if id(p) not in head_ids]
    groups = [{"params": body, "lr": config.lr_body}]
    if head:
        groups.append({"params": head, "lr": config.lr_head})
    optimizer = torch.optim.AdamW(groups, weight_decay=config.weight_decay)
    return optimizer, torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)


def train_body_supervised(
    base: EuroSAT,
    base_idx: np.ndarray,
    base_classes: Sequence[int],
    config: BaseTrainingConfig | None = None,
    seed: int = 0,
    device: torch.device | None = None,
) -> nn.Module:
    """Ordinary classification on the base classes; returns the body (head removed)."""
    config = config or BaseTrainingConfig()
    device = device or get_device()
    torch.manual_seed(seed)
    label_map = torch.full((max(base_classes) + 1,), -1, dtype=torch.long)
    label_map[list(base_classes)] = torch.arange(len(base_classes))

    model = build_resnet18(num_classes=len(base_classes), pretrained=config.pretrained).to(device)
    loader = DataLoader(
        EuroSATSubset(base, base_idx, train_transform(config.image_size)),
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=config.num_workers,
        persistent_workers=config.num_workers > 0,
    )
    steps = config.epochs * len(loader)
    optimizer, scheduler = _optimizer(model, config, steps)
    scaler = torch.amp.GradScaler(device.type, enabled=config.use_amp and device.type == "cuda")

    model.train()  # plenty of data here, so BatchNorm may update normally
    for _ in range(config.epochs):
        for images, labels in loader:
            images, labels = images.to(device), label_map[labels].to(device)
            with torch.autocast(device.type, enabled=scaler.is_enabled()):
                loss = F.cross_entropy(model(images), labels)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

    model.fc = nn.Identity()
    return model.eval()


def train_body_episodic(
    base: EuroSAT,
    base_idx: np.ndarray,
    base_classes: Sequence[int],
    config: BaseTrainingConfig | None = None,
    seed: int = 0,
    device: torch.device | None = None,
) -> nn.Module:
    """ProtoNet-style episodic training on the base classes; returns the body."""
    config = config or BaseTrainingConfig()
    device = device or get_device()
    torch.manual_seed(seed)

    targets = np.asarray(base.targets)[base_idx]
    positions_by_class = [np.flatnonzero(targets == c) for c in base_classes]
    sampler = EpisodeSampler(positions_by_class, config.k_shot, config.n_query, config.episodes, seed)
    loader = DataLoader(
        EuroSATSubset(base, base_idx, train_transform(config.image_size)),
        batch_sampler=sampler,
        num_workers=config.num_workers,
        persistent_workers=config.num_workers > 0,
    )

    model = build_resnet18(num_classes=None, pretrained=config.pretrained).to(device)
    optimizer, scheduler = _optimizer(model, config, config.episodes)
    scaler = torch.amp.GradScaler(device.type, enabled=config.use_amp and device.type == "cuda")

    model.train()
    for images, _ in loader:
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            embeddings = model(images.to(device))
        loss, _ = prototypical_loss(
            embeddings, len(base_classes), config.k_shot, config.n_query, config.scale
        )
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
    return model.eval()


def embed_indices(
    body: nn.Module, base: EuroSAT, indices: np.ndarray, num_workers: int = 4
) -> torch.Tensor:
    """Embeddings of the given images in a (len(base), D) table; other rows stay zero."""
    features, _ = extract_features(
        body, EuroSATSubset(base, indices, eval_transform()), num_workers=num_workers
    )
    table = torch.zeros(len(base), features.shape[1])
    table[torch.as_tensor(indices)] = features
    return table


def evaluate_novel_protonet(
    features: torch.Tensor,
    labels: np.ndarray,
    pool_idx: np.ndarray,
    test_idx: np.ndarray,
    novel_classes: Sequence[int],
    k_shot: int,
    seed: int,
) -> float:
    """One N-way K-shot ProtoNet episode on the novel classes: test accuracy."""
    novel = np.asarray(novel_classes)
    support = sample_support(labels, pool_idx, k_shot, seed, classes=novel)
    test = test_idx[np.isin(labels[test_idx], novel)]
    remap = {c: i for i, c in enumerate(novel)}
    support_labels = torch.tensor([remap[c] for c in labels[support]])
    test_labels = np.array([remap[c] for c in labels[test]])
    prototypes = compute_prototypes(features[torch.as_tensor(support)], support_labels, len(novel))
    predictions = prototype_logits(features[torch.as_tensor(test)], prototypes).argmax(dim=1)
    return float((predictions.numpy() == test_labels).mean())
