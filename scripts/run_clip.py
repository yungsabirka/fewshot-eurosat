"""CLIP experiments: zero-shot classification and ProtoNet on CLIP image embeddings.

Rows for "CLIP zero-shot" (stored as K = 0) and "CLIP ProtoNet" replace any
earlier CLIP rows in results/results.csv, using the same test set and seeds as
scripts/run_experiments.py. Run scripts/make_figures.py afterwards.

Usage:
    python scripts/run_clip.py [--seeds 20]
Runtime: about 2 minutes (one pass of CLIP over 27,000 images, then cached).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from fewshot_eurosat.clip import (
    class_text_embeddings,
    load_clip,
    load_or_compute_clip_features,
    zero_shot_predict,
)
from fewshot_eurosat.data import CLASSES, NUM_CLASSES, PROJECT_ROOT, make_test_split, sample_support
from fewshot_eurosat.protonet import evaluate_protonet

RESULTS_CSV = PROJECT_ROOT / "results" / "results.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    args = parser.parse_args()

    bank = load_or_compute_clip_features()
    labels = bank.labels.numpy()
    pool_idx, test_idx = make_test_split(labels)
    rows = []

    model, tokenizer = load_clip()
    predictions = zero_shot_predict(bank.features[test_idx], class_text_embeddings(model, tokenizer))
    correct = predictions.numpy() == labels[test_idx]
    rows.append({"method": "CLIP zero-shot", "k_shot": 0, "seed": 0, "accuracy": 100 * correct.mean()})
    print(f"CLIP zero-shot accuracy: {100 * correct.mean():.1f}%")
    for label, name in enumerate(CLASSES):
        mask = labels[test_idx] == label
        print(f"  {name:<22} {100 * correct[mask].mean():5.1f}%")

    for k_shot in (1, 5, 10):
        accuracies = []
        for seed in range(args.seeds):
            support_idx = sample_support(labels, pool_idx, k_shot, seed)
            accuracy, _ = evaluate_protonet(
                bank.features, bank.labels, support_idx, test_idx, NUM_CLASSES
            )
            accuracies.append(100 * accuracy)
            rows.append(
                {"method": "CLIP ProtoNet", "k_shot": k_shot, "seed": seed, "accuracy": 100 * accuracy}
            )
        print(f"CLIP ProtoNet K={k_shot:<2} {np.mean(accuracies):.1f} ± {np.std(accuracies, ddof=1):.1f}")

    results = pd.read_csv(RESULTS_CSV)
    results = results[~results.method.str.startswith("CLIP")]
    pd.concat([results, pd.DataFrame(rows)]).round(3).to_csv(RESULTS_CSV, index=False)
    print(f"Updated {RESULTS_CSV}")


if __name__ == "__main__":
    main()
