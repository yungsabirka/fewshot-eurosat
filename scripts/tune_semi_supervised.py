"""Choose the soft k-means and pseudo-labelling settings on the validation split.

Support sets are drawn from the pool minus the validation images; the rest of
that pool is the unlabelled data. The test set is never touched.

Usage:
    python scripts/tune_semi_supervised.py
Output:
    results/semi_supervised_tuning.csv
Runtime: about 2 minutes (CPU only, cached features).
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd

from fewshot_eurosat.data import (
    NUM_CLASSES,
    PROJECT_ROOT,
    make_test_split,
    make_validation_split,
    sample_support,
)
from fewshot_eurosat.features import load_or_compute_resnet18_features
from fewshot_eurosat.linear_probe import evaluate_linear_probe
from fewshot_eurosat.protonet import evaluate_protonet
from fewshot_eurosat.semi_supervised import evaluate_pseudo_labelling, evaluate_soft_kmeans

K_SHOTS = (1, 5, 10)
SCHEDULES = ((10,), (10, 25, 50), (25, 50, 100, 200), (50, 100, 200, 400))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    args = parser.parse_args()

    bank = load_or_compute_resnet18_features()
    labels = bank.labels.numpy()
    pool_idx, _ = make_test_split(labels)  # the test indices are deliberately unused
    support_pool, val_idx = make_validation_split(labels, pool_idx)

    def draws(k_shot: int):
        for seed in range(args.seeds):
            support = sample_support(labels, support_pool, k_shot, 100 + seed)
            yield support, np.setdiff1d(support_pool, support)

    rows = []

    def add(method: str, setting: str, k_shot: int, accuracies: list[float]) -> None:
        rows.append({"method": method, "setting": setting, "k_shot": k_shot,
                     "val_acc": 100 * float(np.mean(accuracies))})

    for k_shot in K_SHOTS:
        add("ProtoNet", "none", k_shot, [
            evaluate_protonet(bank.features, bank.labels, s, val_idx, NUM_CLASSES)[0]
            for s, _ in draws(k_shot)
        ])
        add("Linear probe", "none", k_shot, [
            evaluate_linear_probe(bank.features, bank.labels, s, val_idx)[0]
            for s, _ in draws(k_shot)
        ])
        for temperature, n_iter, weight in itertools.product(
            (0.01, 0.02, 0.05, 0.1), (1, 3, 10), (1.0, 0.05)
        ):
            add("Soft k-means", f"T={temperature} iter={n_iter} w={weight}", k_shot, [
                evaluate_soft_kmeans(
                    bank.features, bank.labels, s, u, val_idx, NUM_CLASSES,
                    n_iter=n_iter, temperature=temperature, unlabelled_weight=weight,
                )[0]
                for s, u in draws(k_shot)
            ])
        for schedule in SCHEDULES:
            add("Pseudo-labelling", "per class " + "-".join(map(str, schedule)), k_shot, [
                evaluate_pseudo_labelling(bank.features, bank.labels, s, u, val_idx, schedule).accuracy
                for s, u in draws(k_shot)
            ])
        print(f"K={k_shot} done")

    table = pd.DataFrame(rows)
    table.round(2).to_csv(PROJECT_ROOT / "results" / "semi_supervised_tuning.csv", index=False)
    wide = table.pivot_table(index=["method", "setting"], columns="k_shot", values="val_acc")
    wide["mean"] = wide.mean(axis=1)
    for method, group in wide.groupby(level="method"):
        print(f"\n{method}: best settings by mean validation accuracy over K")
        print(group.sort_values("mean", ascending=False).head(3).round(1).to_string())


if __name__ == "__main__":
    main()
