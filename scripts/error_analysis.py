"""Error analysis: the most confused class pairs and a gallery of Highway/River mistakes.

Usage:
    python scripts/error_analysis.py [--k-shot 5] [--seed 0]
Output:
    results/top_confusions.csv
    results/figures/highway_river_errors.png
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fewshot_eurosat.data import (
    CLASSES,
    NUM_CLASSES,
    PROJECT_ROOT,
    load_eurosat,
    make_test_split,
    sample_support,
)
from fewshot_eurosat.features import load_or_compute_resnet18_features
from fewshot_eurosat.protonet import evaluate_protonet

RESULTS_DIR = PROJECT_ROOT / "results"
HIGHWAY, RIVER = CLASSES.index("Highway"), CLASSES.index("River")


def top_confusions(method: str = "ProtoNet", top: int = 6) -> pd.DataFrame:
    """Most frequent (true, predicted) pairs at K = 5, as % of the true class."""
    confusion = pd.read_csv(RESULTS_DIR / "confusion_k5.csv")
    confusion = confusion[confusion.method == method].copy()
    totals = confusion.groupby("true")["count"].transform("sum")
    confusion["percent_of_true_class"] = 100 * confusion["count"] / totals
    errors = confusion[confusion.true != confusion.predicted]
    return errors.sort_values("percent_of_true_class", ascending=False).head(top)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k-shot", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--per-row", type=int, default=6)
    args = parser.parse_args()

    table = top_confusions()
    table.round(2).to_csv(RESULTS_DIR / "top_confusions.csv", index=False)
    print("Most confused pairs (ProtoNet, K = 5, summed over seeds):")
    print(table[["true", "predicted", "percent_of_true_class"]].round(1).to_string(index=False))

    dataset = load_eurosat()
    bank = load_or_compute_resnet18_features()
    labels = bank.labels.numpy()
    pool_idx, test_idx = make_test_split(labels)
    support_idx = sample_support(labels, pool_idx, args.k_shot, args.seed)
    _, predictions = evaluate_protonet(bank.features, bank.labels, support_idx, test_idx, NUM_CLASSES)
    predictions = predictions.numpy()
    true = labels[test_idx]

    rng = np.random.default_rng(args.seed)
    highway_as_river = test_idx[(true == HIGHWAY) & (predictions == RIVER)]
    river_as_highway = test_idx[(true == RIVER) & (predictions == HIGHWAY)]
    rows = [
        ("Labelled\nHighway", support_idx[labels[support_idx] == HIGHWAY]),
        ("Labelled\nRiver", support_idx[labels[support_idx] == RIVER]),
        ("Highway\ncalled River", rng.permutation(highway_as_river)[: args.per_row]),
        ("River\ncalled Highway", rng.permutation(river_as_highway)[: args.per_row]),
    ]

    fig, axes = plt.subplots(len(rows), args.per_row, figsize=(1.7 * args.per_row, 1.9 * len(rows)))
    for row, (title, indices) in enumerate(rows):
        for col in range(args.per_row):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])
            if col < len(indices):
                ax.imshow(dataset[int(indices[col])][0])
            else:
                ax.axis("off")
        axes[row, 0].set_ylabel(title, rotation=0, ha="right", va="center", fontsize=9)
    fig.suptitle(
        f"ProtoNet, K = {args.k_shot}, seed {args.seed}: the labelled examples and typical mistakes\n"
        f"({len(highway_as_river)} highways called River, {len(river_as_highway)} rivers called "
        f"Highway, out of 500 test images each)",
        fontsize=10,
    )
    fig.tight_layout()
    out_path = RESULTS_DIR / "figures" / "highway_river_errors.png"
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
