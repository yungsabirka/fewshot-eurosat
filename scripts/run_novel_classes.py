"""v1.2: train the body on 5 classes, test 5-way ProtoNet on the 5 other classes.

Both directions are run (train on group A / test on B, then the reverse).
For each direction, three bodies are compared on the same novel-class tasks:
- "ImageNet (frozen)": the v1.0 body, never trained on EuroSAT;
- "Base-trained (supervised)": fine-tuned to classify the 5 base classes;
- "Base-trained (episodic)": trained with ProtoNet episodes on the 5 base classes.

The training uses only pool images of the base classes: no image of a novel
class and no test image is ever seen during training. Settings are fixed in
advance (BaseTrainingConfig), not tuned on these results.

Usage:
    python scripts/run_novel_classes.py [--seeds 20]
    python scripts/run_novel_classes.py --lr-body 1e-5 --output novel_classes_gentle.csv
Output:
    results/novel_classes.csv   one row per (direction, body, K, seed)
    cache/novel_<base>_<method>.pt   trained bodies (not committed)
Runtime: about 15 minutes on an RTX 2060.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
import torch

from fewshot_eurosat.data import CLASSES, PROJECT_ROOT, load_eurosat, make_test_split
from fewshot_eurosat.features import CACHE_DIR, load_or_compute_resnet18_features
from fewshot_eurosat.novel_classes import (
    CLASS_GROUPS,
    BaseTrainingConfig,
    embed_indices,
    evaluate_novel_protonet,
    train_body_episodic,
    train_body_supervised,
)

K_SHOTS = (1, 5, 10)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--lr-body", type=float, default=BaseTrainingConfig().lr_body)
    parser.add_argument("--output", default="novel_classes.csv")
    args = parser.parse_args()
    config = BaseTrainingConfig(lr_body=args.lr_body)

    base_data = load_eurosat()
    labels = np.asarray(base_data.targets)
    pool_idx, test_idx = make_test_split(labels)
    imagenet = load_or_compute_resnet18_features().features

    rows = []
    for base_name, novel_name in (("A", "B"), ("B", "A")):
        base_classes, novel_classes = CLASS_GROUPS[base_name], CLASS_GROUPS[novel_name]
        base_idx = pool_idx[np.isin(labels[pool_idx], base_classes)]
        novel_idx = np.concatenate([
            pool_idx[np.isin(labels[pool_idx], novel_classes)],
            test_idx[np.isin(labels[test_idx], novel_classes)],
        ])
        print(f"\nTrain on {[CLASSES[c] for c in base_classes]} ({len(base_idx)} images)")
        print(f"Test on  {[CLASSES[c] for c in novel_classes]}")

        bodies = {"ImageNet (frozen)": imagenet}
        for name, train in (("Base-trained (supervised)", train_body_supervised),
                            ("Base-trained (episodic)", train_body_episodic)):
            start = time.perf_counter()
            body = train(base_data, base_idx, base_classes, config, seed=0)
            short = "supervised" if "supervised" in name else "episodic"
            torch.save(body.state_dict(), CACHE_DIR / f"novel_{base_name}_{short}_lr{args.lr_body:g}.pt")
            bodies[name] = embed_indices(body, base_data, novel_idx)
            print(f"  {name}: trained and embedded in {time.perf_counter() - start:.0f}s")
            del body
            torch.cuda.empty_cache()

        for body_name, features in bodies.items():
            for k_shot in K_SHOTS:
                for seed in range(args.seeds):
                    accuracy = evaluate_novel_protonet(
                        features, labels, pool_idx, test_idx, novel_classes, k_shot, seed
                    )
                    rows.append({"train_group": base_name, "test_group": novel_name,
                                 "body": body_name, "k_shot": k_shot, "seed": seed,
                                 "accuracy": 100 * accuracy})

    table = pd.DataFrame(rows)
    table.round(3).to_csv(PROJECT_ROOT / "results" / args.output, index=False)
    print("\nNovel-class 5-way accuracy (%), mean over seeds")
    print(table.pivot_table(index=["test_group", "body"], columns="k_shot",
                            values="accuracy").round(1).to_string())
    print("\nAveraged over both directions")
    print(table.pivot_table(index="body", columns="k_shot", values="accuracy").round(1).to_string())


if __name__ == "__main__":
    main()
