"""Tests for the base/novel class split experiment (tiny fake data, CPU)."""

import numpy as np
import torch
from PIL import Image

from fewshot_eurosat.novel_classes import (
    CLASS_GROUPS,
    BaseTrainingConfig,
    EpisodeSampler,
    evaluate_novel_protonet,
    prototypical_loss,
    train_body_episodic,
    train_body_supervised,
)

CPU = torch.device("cpu")


class FakeEuroSAT(list):
    """A list of (PIL image, label) with a .targets attribute, like torchvision's EuroSAT."""

    def __init__(self, per_class: int = 6) -> None:
        rng = np.random.default_rng(0)
        items = [
            (Image.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)), label)
            for label in range(10)
            for _ in range(per_class)
        ]
        super().__init__(items)
        self.targets = [label for _, label in items]


def test_groups_split_all_classes():
    a, b = set(CLASS_GROUPS["A"]), set(CLASS_GROUPS["B"])
    assert not a & b and a | b == set(range(10))


def test_episode_sampler_layout():
    positions = [np.arange(0, 10), np.arange(10, 20), np.arange(20, 30)]
    episode = next(iter(EpisodeSampler(positions, k_shot=2, n_query=3, episodes=1)))
    assert len(episode) == 3 * 5
    for c in range(3):
        block = episode[c * 5 : (c + 1) * 5]
        assert all(10 * c <= p < 10 * (c + 1) for p in block)
        assert len(set(block)) == 5


def test_prototypical_loss_rewards_separated_classes():
    n_way, k, q = 3, 2, 2
    centres = torch.eye(n_way, 8) * 5
    good = centres.repeat_interleave(k + q, dim=0) + 0.01 * torch.randn(n_way * (k + q), 8)
    loss_good, acc_good = prototypical_loss(good, n_way, k, q)
    loss_bad, _ = prototypical_loss(torch.randn(n_way * (k + q), 8), n_way, k, q)
    assert acc_good == 1.0 and loss_good < loss_bad


def test_training_returns_embedding_bodies_without_touching_novel_classes():
    base = FakeEuroSAT()
    labels = np.asarray(base.targets)
    base_classes = CLASS_GROUPS["A"]
    base_idx = np.flatnonzero(np.isin(labels, base_classes))
    config = BaseTrainingConfig(
        epochs=1, episodes=2, batch_size=8, k_shot=1, n_query=1, image_size=32,
        num_workers=0, pretrained=False,
    )
    for train in (train_body_supervised, train_body_episodic):
        body = train(base, base_idx, base_classes, config, seed=0, device=CPU)
        assert body(torch.randn(2, 3, 32, 32)).shape == (2, 512)


def test_evaluate_novel_protonet_on_separable_features():
    labels = np.repeat(np.arange(10), 20)
    features = torch.eye(10)[labels] * 3 + 0.01 * torch.randn(200, 10)
    pool = np.arange(200)[np.arange(200) % 2 == 0]
    test = np.arange(200)[np.arange(200) % 2 == 1]
    accuracy = evaluate_novel_protonet(features, labels, pool, test, CLASS_GROUPS["B"], 1, 0)
    assert accuracy == 1.0
