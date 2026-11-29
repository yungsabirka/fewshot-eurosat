"""Compare ProtoNet design choices: distance metric and L2 normalisation.

Runs 20 random support sets for each K on the cached ResNet18 features
(about 2 seconds in total).

Usage:
    python scripts/protonet_ablation.py
Output:
    results/protonet_ablation.csv
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd

from fewshot_eurosat.data import NUM_CLASSES, PROJECT_ROOT, make_test_split, sample_support
from fewshot_eurosat.features import load_or_compute_resnet18_features
from fewshot_eurosat.protonet import evaluate_protonet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()

    bank = load_or_compute_resnet18_features()
    labels = bank.labels.numpy()
    pool_idx, test_idx = make_test_split(labels)

    rows = []
    for metric, l2_normalize, k_shot in itertools.product(
        ["euclidean", "cosine"], [False, True], [1, 5, 10]
    ):
        accuracies = [
            evaluate_protonet(
                bank.features,
                bank.labels,
                sample_support(labels, pool_idx, k_shot, seed),
                test_idx,
                NUM_CLASSES,
                metric,
                l2_normalize,
            )[0]
            for seed in range(args.seeds)
        ]
        rows.append(
            {
                "metric": metric,
                "l2_normalize": l2_normalize,
                "k_shot": k_shot,
                "mean_acc": 100 * np.mean(accuracies),
                "std_acc": 100 * np.std(accuracies),
            }
        )

    table = pd.DataFrame(rows)
    out_path = PROJECT_ROOT / "results" / "protonet_ablation.csv"
    table.round(2).to_csv(out_path, index=False)
    pivot = table.assign(
        result=table.mean_acc.map("{:.1f}".format) + " ± " + table.std_acc.map("{:.1f}".format)
    ).pivot(index=["metric", "l2_normalize"], columns="k_shot", values="result")
    print(pivot.to_string())
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
