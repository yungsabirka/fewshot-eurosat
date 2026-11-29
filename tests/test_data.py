"""Tests for the test split and the few-shot sampler.

Most tests use synthetic labels, so they run without the dataset on disk.
"""

import numpy as np
import pytest
import torch
from PIL import Image

from fewshot_eurosat.data import (
    DATA_ROOT,
    NUM_CLASSES,
    EuroSATSubset,
    RandomRot90,
    eval_transform,
    make_test_split,
    sample_support,
    train_transform,
)

# 10 classes x 100 images each, shuffled like a real dataset.
FAKE_TARGETS = np.random.default_rng(123).permutation(np.repeat(np.arange(NUM_CLASSES), 100))


def test_test_split_is_stratified_and_disjoint():
    pool, test = make_test_split(FAKE_TARGETS, test_fraction=0.2)
    assert len(test) == 200 and len(pool) == 800
    assert len(np.intersect1d(pool, test)) == 0
    counts = np.bincount(FAKE_TARGETS[test], minlength=NUM_CLASSES)
    assert (counts == 20).all()


def test_test_split_is_fixed():
    _, test_a = make_test_split(FAKE_TARGETS)
    _, test_b = make_test_split(FAKE_TARGETS)
    np.testing.assert_array_equal(test_a, test_b)


@pytest.mark.parametrize("k_shot", [1, 5, 10])
def test_support_has_k_per_class_and_no_test_leakage(k_shot):
    pool, test = make_test_split(FAKE_TARGETS)
    support = sample_support(FAKE_TARGETS, pool, k_shot, seed=0)
    assert len(support) == k_shot * NUM_CLASSES
    assert len(np.unique(support)) == len(support)
    assert (np.bincount(FAKE_TARGETS[support], minlength=NUM_CLASSES) == k_shot).all()
    assert len(np.intersect1d(support, test)) == 0


def test_support_is_reproducible_and_changes_with_seed():
    pool, _ = make_test_split(FAKE_TARGETS)
    a = sample_support(FAKE_TARGETS, pool, 5, seed=1)
    b = sample_support(FAKE_TARGETS, pool, 5, seed=1)
    c = sample_support(FAKE_TARGETS, pool, 5, seed=2)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_support_rejects_bad_k():
    pool, _ = make_test_split(FAKE_TARGETS)
    with pytest.raises(ValueError):
        sample_support(FAKE_TARGETS, pool, 0, seed=0)


def test_transforms_output_shape():
    image = Image.new("RGB", (64, 64), color=(10, 120, 40))
    for transform in (eval_transform(224), train_transform(224)):
        tensor = transform(image)
        assert tensor.shape == (3, 224, 224)
        assert tensor.dtype == torch.float32


def test_rot90_keeps_size():
    image = Image.new("RGB", (64, 64))
    assert RandomRot90()(image).size == (64, 64)


@pytest.mark.skipif(not (DATA_ROOT / "eurosat").exists(), reason="EuroSAT not downloaded")
def test_real_dataset_split():
    from fewshot_eurosat.data import load_eurosat

    dataset = load_eurosat()
    assert len(dataset) == 27_000
    pool, test = make_test_split(dataset.targets)
    assert len(test) == 5_400
    support = sample_support(dataset.targets, pool, 5, seed=0)
    subset = EuroSATSubset(dataset, support, eval_transform(224))
    image, label = subset[0]
    assert image.shape == (3, 224, 224) and label == 0


def test_validation_split_stays_inside_pool():
    from fewshot_eurosat.data import make_validation_split

    pool, test = make_test_split(FAKE_TARGETS)
    support_pool, val = make_validation_split(FAKE_TARGETS, pool, val_size=100)
    assert len(val) == 100 and len(support_pool) == len(pool) - 100
    assert len(np.intersect1d(val, test)) == 0
    assert len(np.intersect1d(val, support_pool)) == 0
    assert (np.bincount(FAKE_TARGETS[val], minlength=NUM_CLASSES) == 10).all()
