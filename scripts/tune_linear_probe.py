"""Choose the linear probe's regularisation C on a validation split (not the test set).

Usage:
    python scripts/tune_linear_probe.py
"""

from __future__ import annotations

import argparse

import numpy as np

from fewshot_eurosat.data import make_test_split, make_validation_split, sample_support
from fewshot_eurosat.features import load_or_compute_resnet18_features
from fewshot_eurosat.linear_probe import evaluate_linear_probe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()

    bank = load_or_compute_resnet18_features()
    labels = bank.labels.numpy()
    pool_idx, _ = make_test_split(labels)  # the test indices are deliberately unused
    support_pool, val_idx = make_validation_split(labels, pool_idx)

    print("Validation accuracy (%), mean over seeds")
    print(f"{'C':>6} {'K=1':>6} {'K=5':>6} {'K=10':>6}")
    for C in [0.1, 1.0, 10.0, 100.0]:
        means = []
        for k_shot in [1, 5, 10]:
            accuracies = [
                evaluate_linear_probe(
                    bank.features,
                    bank.labels,
                    sample_support(labels, support_pool, k_shot, 100 + seed),
                    val_idx,
                    C,
                )[0]
                for seed in range(args.seeds)
            ]
            means.append(100 * np.mean(accuracies))
        print(f"{C:>6} " + " ".join(f"{m:>6.1f}" for m in means))


if __name__ == "__main__":
    main()
