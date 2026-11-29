"""Embed all EuroSAT images with the frozen ImageNet ResNet18 and cache them.

Usage:
    python scripts/extract_features.py [--image-size 224] [--recompute]
Output:
    cache/resnet18_224px.pt  (not committed, about 55 MB)
"""

from __future__ import annotations

import argparse
import time

from fewshot_eurosat.features import cache_path, load_or_compute_resnet18_features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    start = time.perf_counter()
    bank = load_or_compute_resnet18_features(args.image_size, args.num_workers, args.recompute)
    print(f"Features {tuple(bank.features.shape)}, labels {tuple(bank.labels.shape)} "
          f"in {time.perf_counter() - start:.1f}s -> {cache_path('resnet18', args.image_size)}")


if __name__ == "__main__":  # required on Windows when DataLoader uses worker processes
    main()
