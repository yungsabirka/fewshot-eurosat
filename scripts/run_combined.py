"""Both v1.1 ideas together: unlabelled images on top of rotation-averaged embeddings.

Uses the same settings as before (chosen on the validation split with plain
embeddings), the same test set and the same seeds.

Usage:
    python scripts/run_combined.py [--seeds 20]
Output:
    rows added to results/results.csv (older rows of these methods replaced)
Runtime: about 2 minutes (CPU only, cached features).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from fewshot_eurosat.data import NUM_CLASSES, PROJECT_ROOT, make_test_split, sample_support
from fewshot_eurosat.features import load_or_compute_resnet18_dihedral_features
from fewshot_eurosat.semi_supervised import evaluate_pseudo_labelling, evaluate_soft_kmeans

RESULTS_CSV = PROJECT_ROOT / "results" / "results.csv"
METHODS = (
    "ProtoNet + rotation-avg + soft k-means",
    "Linear probe + rotation-avg + pseudo-labels",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()

    bank = load_or_compute_resnet18_dihedral_features()
    labels = bank.labels.numpy()
    pool_idx, test_idx = make_test_split(labels)

    rows = []
    for k_shot in (1, 5, 10):
        for seed in range(args.seeds):
            support_idx = sample_support(labels, pool_idx, k_shot, seed)
            unlabelled_idx = np.setdiff1d(pool_idx, support_idx)
            accuracy, _ = evaluate_soft_kmeans(
                bank.features, bank.labels, support_idx, unlabelled_idx, test_idx, NUM_CLASSES
            )
            rows.append({"method": METHODS[0], "k_shot": k_shot, "seed": seed, "accuracy": 100 * accuracy})
            result = evaluate_pseudo_labelling(
                bank.features, bank.labels, support_idx, unlabelled_idx, test_idx
            )
            rows.append({"method": METHODS[1], "k_shot": k_shot, "seed": seed,
                         "accuracy": 100 * result.accuracy})

    new = pd.DataFrame(rows)
    results = pd.read_csv(RESULTS_CSV)
    results = results[~results.method.isin(METHODS)]
    pd.concat([results, new]).round(3).to_csv(RESULTS_CSV, index=False)
    print(new.groupby(["method", "k_shot"]).accuracy.agg(["mean", "std"]).round(1).to_string())


if __name__ == "__main__":
    main()
