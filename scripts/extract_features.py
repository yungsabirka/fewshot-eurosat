"""Embed all EuroSAT images with the frozen ImageNet ResNet18 and cache them.

Usage:
    python scripts/extract_features.py [--image-size 224] [--recompute] [--dihedral]
Output:
    cache/resnet18_224px.pt            (not committed, about 55 MB)
    cache/resnet18_dihedral_224px.pt   with --dihedral: mean over 8 rotations/flips (about 8 min)
"""

from __future__ import annotations

import argparse
import time

from fewshot_eurosat.features import (
    cache_path,
    load_or_compute_resnet18_dihedral_features,
    load_or_compute_resnet18_features,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--dihedral", action="store_true", help="average over 8 rotations/flips")
    args = parser.parse_args()

    start = time.perf_counter()
    load = load_or_compute_resnet18_dihedral_features if args.dihedral else load_or_compute_resnet18_features
    name = "resnet18_dihedral" if args.dihedral else "resnet18"
    bank = load(args.image_size, args.num_workers, args.recompute)
    print(f"Features {tuple(bank.features.shape)}, labels {tuple(bank.labels.shape)} "
          f"in {time.perf_counter() - start:.1f}s -> {cache_path(name, args.image_size)}")


if __name__ == "__main__":  # required on Windows when DataLoader uses worker processes
    main()
