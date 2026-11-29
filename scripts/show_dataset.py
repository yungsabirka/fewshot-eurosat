"""Print the split sizes and save a grid with example images of every class.

Usage:
    python scripts/show_dataset.py
Output:
    results/figures/eurosat_examples.png
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from fewshot_eurosat.data import (
    CLASSES,
    NUM_CLASSES,
    PROJECT_ROOT,
    load_eurosat,
    make_test_split,
    sample_support,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=5, help="images shown per class")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    dataset = load_eurosat()
    targets = np.asarray(dataset.targets)
    pool, test = make_test_split(targets)

    print(f"Total images: {len(dataset)}  pool: {len(pool)}  test: {len(test)}")
    for label, name in enumerate(CLASSES):
        print(f"  {name:<22} pool {np.sum(targets[pool] == label):>5}  "
              f"test {np.sum(targets[test] == label):>4}")

    support = sample_support(targets, pool, args.per_class, args.seed)
    fig, axes = plt.subplots(
        NUM_CLASSES, args.per_class, figsize=(1.6 * args.per_class, 1.6 * NUM_CLASSES)
    )
    for ax, index in zip(axes.flat, support):
        image, label = dataset[int(index)]
        ax.imshow(image)
        ax.set_xticks([])
        ax.set_yticks([])
    for label, name in enumerate(CLASSES):
        axes[label, 0].set_ylabel(name, rotation=0, ha="right", va="center", fontsize=9)
    fig.suptitle(f"EuroSAT: {args.per_class} random images per class (64x64 px)")
    fig.tight_layout()

    out_path = PROJECT_ROOT / "results" / "figures" / "eurosat_examples.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
