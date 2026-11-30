"""Rotation-invariant embeddings: augmented prototypes and test-time augmentation (TTA).

Every image's embedding is replaced by the mean over its 8 rotations/flips
(cache built by `python scripts/extract_features.py --dihedral`). Same test set
and seeds as scripts/run_experiments.py, so results pair with v1.0.

Variants:
- "ProtoNet + rotation-avg prototypes": only the labelled images use the 8-view mean;
- "ProtoNet + rotation-avg + TTA": labelled and test images both use it;
- "Linear probe + rotation-avg + TTA": train and test on the 8-view means;
- fine-tuning at K = 5: the same trained model scored with and without TTA.

Usage:
    python scripts/run_rotation_invariance.py [--seeds 20] [--finetune-seeds 5]
Output:
    rows added to results/results.csv (older rows of these methods replaced)
    results/per_class_rotation.csv   per-class accuracy at K = 5, before and after
    results/finetune_tta.csv         fine-tuning accuracy without / with TTA, per seed
Runtime: about 5 minutes on an RTX 2060 (the fine-tuning part).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from fewshot_eurosat.data import (
    CLASSES,
    NUM_CLASSES,
    PROJECT_ROOT,
    load_eurosat,
    make_test_split,
    sample_support,
)
from fewshot_eurosat.features import (
    load_or_compute_resnet18_dihedral_features,
    load_or_compute_resnet18_features,
)
from fewshot_eurosat.finetune import finetune_resnet18, make_eval_loader, predict_with_tta
from fewshot_eurosat.linear_probe import evaluate_linear_probe
from fewshot_eurosat.protonet import compute_prototypes, prototype_logits

RESULTS_DIR = PROJECT_ROOT / "results"
METHODS = (
    "ProtoNet + rotation-avg prototypes",
    "ProtoNet + rotation-avg + TTA",
    "Linear probe + rotation-avg + TTA",
    "Fine-tuning + TTA",
)
PER_CLASS_K = 5


def protonet_predictions(support_features, support_labels, query_features) -> np.ndarray:
    prototypes = compute_prototypes(support_features, support_labels, NUM_CLASSES)
    return prototype_logits(query_features, prototypes).argmax(dim=1).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--finetune-seeds", type=int, default=5)
    args = parser.parse_args()

    plain = load_or_compute_resnet18_features()
    rotated = load_or_compute_resnet18_dihedral_features()
    labels = plain.labels.numpy()
    pool_idx, test_idx = make_test_split(labels)
    test_labels = labels[test_idx]
    s_test = torch.as_tensor(test_idx)

    rows, per_class = [], []
    for k_shot in (1, 5, 10):
        for seed in range(args.seeds):
            support_idx = sample_support(labels, pool_idx, k_shot, seed)
            s = torch.as_tensor(support_idx)
            variants = {
                "ProtoNet": protonet_predictions(plain.features[s], plain.labels[s], plain.features[s_test]),
                METHODS[0]: protonet_predictions(rotated.features[s], plain.labels[s], plain.features[s_test]),
                METHODS[1]: protonet_predictions(rotated.features[s], plain.labels[s], rotated.features[s_test]),
            }
            for method in METHODS[:2]:
                accuracy = float((variants[method] == test_labels).mean())
                rows.append({"method": method, "k_shot": k_shot, "seed": seed, "accuracy": 100 * accuracy})
            accuracy, _ = evaluate_linear_probe(rotated.features, rotated.labels, support_idx, test_idx)
            rows.append({"method": METHODS[2], "k_shot": k_shot, "seed": seed, "accuracy": 100 * accuracy})

            if k_shot == PER_CLASS_K:
                for name in ("ProtoNet", METHODS[1]):
                    for label, class_name in enumerate(CLASSES):
                        mask = test_labels == label
                        per_class.append({
                            "method": name, "seed": seed, "class": class_name,
                            "accuracy": 100 * float((variants[name][mask] == label).mean()),
                            "to_river": 100 * float((variants[name][mask] == CLASSES.index("River")).mean()),
                            "to_highway": 100 * float((variants[name][mask] == CLASSES.index("Highway")).mean()),
                        })

    base = load_eurosat()
    test_loader = make_eval_loader(base, test_idx)
    tta_rows = []
    for seed in range(args.finetune_seeds):
        support_idx = sample_support(labels, pool_idx, PER_CLASS_K, seed)
        model = finetune_resnet18(base, support_idx, seed=seed)
        plain_pred, tta_pred, y = predict_with_tta(model, test_loader)
        tta_rows.append({"seed": seed, "plain": 100 * float((plain_pred == y).mean()),
                         "tta": 100 * float((tta_pred == y).mean())})
        rows.append({"method": METHODS[3], "k_shot": PER_CLASS_K, "seed": seed,
                     "accuracy": tta_rows[-1]["tta"]})
        print(f"Fine-tuning K={PER_CLASS_K} seed={seed}: plain {tta_rows[-1]['plain']:.1f}  "
              f"TTA {tta_rows[-1]['tta']:.1f}")

    results = pd.read_csv(RESULTS_DIR / "results.csv")
    results = results[~results.method.isin(METHODS)]
    new = pd.DataFrame(rows)
    pd.concat([results, new]).round(3).to_csv(RESULTS_DIR / "results.csv", index=False)
    pd.DataFrame(per_class).round(2).to_csv(RESULTS_DIR / "per_class_rotation.csv", index=False)
    pd.DataFrame(tta_rows).round(2).to_csv(RESULTS_DIR / "finetune_tta.csv", index=False)

    print(new.groupby(["method", "k_shot"]).accuracy.agg(["mean", "std"]).round(1).to_string())
    summary = pd.DataFrame(per_class).groupby(["class", "method"])[["accuracy", "to_river", "to_highway"]].mean()
    print(summary.unstack("method").round(1).to_string())


if __name__ == "__main__":
    main()
