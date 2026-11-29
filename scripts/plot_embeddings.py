"""Project the 512-d ResNet18 embeddings of the test set to 2-D with t-SNE.

If images of the same class land close together, a nearest-prototype classifier
has a good chance of working even with very few labelled examples.

Usage:
    python scripts/plot_embeddings.py
Output:
    results/figures/tsne_resnet18.png
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE

from fewshot_eurosat.data import CLASSES, PROJECT_ROOT, make_test_split
from fewshot_eurosat.features import load_or_compute_resnet18_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-points", type=int, default=3000, help="subsample for speed")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    bank = load_or_compute_resnet18_features()
    labels = bank.labels.numpy()
    _, test_idx = make_test_split(labels)
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(test_idx, size=min(args.max_points, len(test_idx)), replace=False)

    points = TSNE(n_components=2, perplexity=30, init="pca", random_state=args.seed).fit_transform(
        bank.features[idx].numpy()
    )

    fig, ax = plt.subplots(figsize=(8, 7))
    cmap = plt.get_cmap("tab10")
    for label, name in enumerate(CLASSES):
        mask = labels[idx] == label
        ax.scatter(points[mask, 0], points[mask, 1], s=6, color=cmap(label), label=name, alpha=0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"t-SNE of frozen ImageNet ResNet18 embeddings ({len(idx)} test images)")
    ax.legend(markerscale=3, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()

    out_path = PROJECT_ROOT / "results" / "figures" / "tsne_resnet18.png"
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
