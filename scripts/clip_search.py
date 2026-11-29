"""Text-to-image search over the test set with CLIP.

Each query is embedded once; the test images are ranked by cosine similarity
to it. The title of each image shows its true EuroSAT label and the similarity.

Usage:
    python scripts/clip_search.py
    python scripts/clip_search.py --query "a river crossing farmland" --query "a marina"
Output:
    results/figures/clip_search.png
"""

from __future__ import annotations

import argparse
import textwrap

import matplotlib.pyplot as plt

from fewshot_eurosat.clip import encode_text, load_clip, load_or_compute_clip_features, search
from fewshot_eurosat.data import CLASSES, PROJECT_ROOT, load_eurosat, make_test_split

DEFAULT_QUERIES = (
    "a satellite photo of a river winding through fields",
    "a satellite photo of a motorway interchange",
    "a satellite photo of a lake shore with a town",
    "a satellite photo of large warehouses and parking lots",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", action="append", help="repeat for several queries")
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args()
    queries = args.query or list(DEFAULT_QUERIES)

    dataset = load_eurosat()
    bank = load_or_compute_clip_features()
    _, test_idx = make_test_split(bank.labels.numpy())
    model, tokenizer = load_clip()
    query_features = encode_text(model, tokenizer, queries)

    fig, axes = plt.subplots(
        len(queries), args.top_k, figsize=(1.9 * args.top_k, 2.3 * len(queries)), squeeze=False
    )
    for row, (query, feature) in enumerate(zip(queries, query_features)):
        scores, rows = search(bank.features[test_idx], feature, args.top_k)
        for col, (score, r) in enumerate(zip(scores, rows)):
            image, label = dataset[int(test_idx[r])]
            ax = axes[row, col]
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"{CLASSES[label]}\n{score:.2f}", fontsize=8)
        axes[row, 0].set_ylabel(
            query.replace("a satellite photo of ", "").replace(" ", "\n", 2), fontsize=9,
            rotation=0, ha="right", va="center",
        )
    fig.suptitle("CLIP text-to-image search on the EuroSAT test set (true label, similarity)")
    fig.tight_layout()

    out_path = PROJECT_ROOT / "results" / "figures" / "clip_search.png"
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
