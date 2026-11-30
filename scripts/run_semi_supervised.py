"""Test-set runs for the methods that also use unlabelled images.

Same test set and seeds as scripts/run_experiments.py, so every row can be
compared pairwise with plain ProtoNet / linear probe on the same support set.

Unlabelled data:
- default: the pool minus the support set (images we have but did not label);
- "transductive": the test images themselves (common in papers, reported
  separately because it uses the images we are scored on, without labels).

Usage:
    python scripts/run_semi_supervised.py [--seeds 20]
Output:
    rows added to results/results.csv (older rows of these methods replaced)
    results/pseudo_label_rounds.csv   pseudo-label count and correctness per round
Runtime: about 2 minutes (CPU only, cached features).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from fewshot_eurosat.data import NUM_CLASSES, PROJECT_ROOT, make_test_split, sample_support
from fewshot_eurosat.features import load_or_compute_resnet18_features
from fewshot_eurosat.semi_supervised import evaluate_pseudo_labelling, evaluate_soft_kmeans

RESULTS_CSV = PROJECT_ROOT / "results" / "results.csv"
METHODS = (
    "ProtoNet + soft k-means",
    "ProtoNet + soft k-means (transductive)",
    "Linear probe + pseudo-labels",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()

    bank = load_or_compute_resnet18_features()
    labels = bank.labels.numpy()
    pool_idx, test_idx = make_test_split(labels)

    rows, round_rows = [], []
    for k_shot in (1, 5, 10):
        for seed in range(args.seeds):
            support_idx = sample_support(labels, pool_idx, k_shot, seed)
            unlabelled_idx = np.setdiff1d(pool_idx, support_idx)

            accuracy, _ = evaluate_soft_kmeans(
                bank.features, bank.labels, support_idx, unlabelled_idx, test_idx, NUM_CLASSES
            )
            rows.append({"method": METHODS[0], "k_shot": k_shot, "seed": seed, "accuracy": 100 * accuracy})

            accuracy, _ = evaluate_soft_kmeans(
                bank.features, bank.labels, support_idx, test_idx, test_idx, NUM_CLASSES
            )
            rows.append({"method": METHODS[1], "k_shot": k_shot, "seed": seed, "accuracy": 100 * accuracy})

            result = evaluate_pseudo_labelling(
                bank.features, bank.labels, support_idx, unlabelled_idx, test_idx
            )
            rows.append({"method": METHODS[2], "k_shot": k_shot, "seed": seed, "accuracy": 100 * result.accuracy})
            for round_number, (count, correct) in enumerate(result.rounds, start=1):
                round_rows.append({"k_shot": k_shot, "seed": seed, "round": round_number,
                                   "pseudo_labels": count, "correct": 100 * correct})

    new = pd.DataFrame(rows)
    results = pd.read_csv(RESULTS_CSV)
    results = results[~results.method.isin(METHODS)]
    pd.concat([results, new]).round(3).to_csv(RESULTS_CSV, index=False)

    rounds = pd.DataFrame(round_rows)
    rounds.round(2).to_csv(PROJECT_ROOT / "results" / "pseudo_label_rounds.csv", index=False)

    print(new.groupby(["method", "k_shot"]).accuracy.agg(["mean", "std"]).round(1).to_string())
    print("\nPseudo-label correctness (%) by round")
    print(rounds.pivot_table(index="k_shot", columns="round", values="correct").round(1).to_string())
    print(f"Updated {RESULTS_CSV}")


if __name__ == "__main__":
    main()
