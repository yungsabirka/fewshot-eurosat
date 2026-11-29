"""Run every method for K = 1, 5, 10 over many random support sets on the test set.

All methods use the same seeds, so seed s means the *same* support images for
every method (a paired comparison). The cheap methods on cached features get
more seeds than full fine-tuning.

Usage:
    python scripts/run_experiments.py [--seeds 20] [--finetune-seeds 10]
Output:
    results/results.csv        one row per (method, K, seed) with test accuracy
    results/confusion_k5.csv   confusion counts at K = 5, summed over seeds
Runtime: about 10 minutes on an RTX 2060, almost all of it fine-tuning.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from fewshot_eurosat.data import (
    CLASSES,
    NUM_CLASSES,
    PROJECT_ROOT,
    load_eurosat,
    make_test_split,
    sample_support,
)
from fewshot_eurosat.features import load_or_compute_resnet18_features
from fewshot_eurosat.finetune import evaluate_finetune, make_eval_loader
from fewshot_eurosat.linear_probe import evaluate_linear_probe
from fewshot_eurosat.protonet import evaluate_protonet

K_SHOTS = (1, 5, 10)
CONFUSION_K = 5
RESULTS_DIR = PROJECT_ROOT / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20, help="seeds for ProtoNet / linear probe")
    parser.add_argument("--finetune-seeds", type=int, default=10)
    args = parser.parse_args()

    base = load_eurosat()
    labels = np.asarray(base.targets)
    pool_idx, test_idx = make_test_split(labels)
    test_labels = labels[test_idx]
    bank = load_or_compute_resnet18_features()

    rows: list[dict] = []
    confusion = {}

    def record(method: str, k_shot: int, seed: int, accuracy: float, predictions) -> None:
        rows.append({"method": method, "k_shot": k_shot, "seed": seed, "accuracy": 100 * accuracy})
        if k_shot == CONFUSION_K:
            matrix = confusion_matrix(test_labels, np.asarray(predictions), labels=range(NUM_CLASSES))
            confusion[method] = confusion.get(method, 0) + matrix

    start = time.perf_counter()
    for k_shot in K_SHOTS:
        for seed in range(args.seeds):
            support_idx = sample_support(labels, pool_idx, k_shot, seed)
            accuracy, predictions = evaluate_protonet(
                bank.features, bank.labels, support_idx, test_idx, NUM_CLASSES
            )
            record("ProtoNet", k_shot, seed, accuracy, predictions)
            accuracy, predictions = evaluate_linear_probe(
                bank.features, bank.labels, support_idx, test_idx
            )
            record("Linear probe", k_shot, seed, accuracy, predictions)
    print(f"ProtoNet and linear probe done in {time.perf_counter() - start:.1f}s")

    test_loader = make_eval_loader(base, test_idx)
    for k_shot in K_SHOTS:
        for seed in range(args.finetune_seeds):
            start = time.perf_counter()
            support_idx = sample_support(labels, pool_idx, k_shot, seed)
            accuracy, predictions = evaluate_finetune(base, support_idx, test_loader, seed=seed)
            record("Fine-tuning", k_shot, seed, accuracy, predictions)
            print(f"Fine-tuning K={k_shot:<2} seed={seed:<2} acc {100 * accuracy:5.1f}  "
                  f"({time.perf_counter() - start:.1f}s)")

    results = pd.DataFrame(rows)
    results.round(3).to_csv(RESULTS_DIR / "results.csv", index=False)

    confusion_rows = [
        {"method": method, "true": CLASSES[i], "predicted": CLASSES[j], "count": int(matrix[i, j])}
        for method, matrix in confusion.items()
        for i in range(NUM_CLASSES)
        for j in range(NUM_CLASSES)
    ]
    pd.DataFrame(confusion_rows).to_csv(RESULTS_DIR / "confusion_k5.csv", index=False)

    summary = results.groupby(["method", "k_shot"]).accuracy.agg(["mean", "std", "count"])
    print(summary.round(1).to_string())


if __name__ == "__main__":
    main()
