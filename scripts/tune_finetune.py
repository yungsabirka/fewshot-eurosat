"""Compare a few fine-tuning settings on a validation split (not the test set).

Each setting changes one thing relative to the default FinetuneConfig.
About 9 minutes on an RTX 2060.

Usage:
    python scripts/tune_finetune.py
Output:
    results/finetune_tuning.csv
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np
import pandas as pd

from fewshot_eurosat.data import (
    PROJECT_ROOT,
    load_eurosat,
    make_test_split,
    make_validation_split,
    sample_support,
)
from fewshot_eurosat.finetune import FinetuneConfig, evaluate_finetune, make_eval_loader

DEFAULT = FinetuneConfig()
SETTINGS = {
    "default (backbone lr 1e-5)": DEFAULT,
    "backbone lr 3e-5": replace(DEFAULT, lr_backbone=3e-5),
    "backbone lr 1e-4": replace(DEFAULT, lr_backbone=1e-4),
    "backbone lr 1e-3": replace(DEFAULT, lr_backbone=1e-3),
    "BatchNorm not frozen": replace(DEFAULT, freeze_bn=False),
    "200 steps": replace(DEFAULT, steps=200),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()

    base = load_eurosat()
    labels = np.asarray(base.targets)
    pool_idx, _ = make_test_split(labels)  # the test indices are deliberately unused
    support_pool, val_idx = make_validation_split(labels, pool_idx)
    val_loader = make_eval_loader(base, val_idx)

    rows = []
    for name, config in SETTINGS.items():
        for k_shot in [1, 5, 10]:
            for seed in range(args.seeds):
                support_idx = sample_support(labels, support_pool, k_shot, 100 + seed)
                accuracy, _ = evaluate_finetune(base, support_idx, val_loader, config, seed)
                rows.append({"setting": name, "k_shot": k_shot, "seed": seed, "acc": 100 * accuracy})
                print(f"{name:<22} K={k_shot:<2} seed={seed} val acc {100 * accuracy:.1f}")

    table = pd.DataFrame(rows)
    out_path = PROJECT_ROOT / "results" / "finetune_tuning.csv"
    table.round(2).to_csv(out_path, index=False)
    summary = table.groupby(["setting", "k_shot"]).acc.agg(["mean", "std"]).unstack("k_shot")
    print(summary.round(1).to_string())
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
