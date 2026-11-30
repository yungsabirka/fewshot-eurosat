Test accuracy (%), mean ± std over n random support sets.

| Method | K = 0 | K = 1 | K = 5 | K = 10 |
| --- | --- | --- | --- | --- |
| ProtoNet |  | 56.4 ± 5.8 (n=20) | 77.3 ± 1.6 (n=20) | 81.1 ± 1.2 (n=20) |
| Linear probe |  | 57.0 ± 5.7 (n=20) | 78.9 ± 1.6 (n=20) | 83.4 ± 1.2 (n=20) |
| Fine-tuning |  | 55.6 ± 4.8 (n=10) | 80.6 ± 1.7 (n=10) | 84.9 ± 1.5 (n=10) |
| CLIP ProtoNet |  | 49.6 ± 6.2 (n=20) | 69.6 ± 2.3 (n=20) | 73.9 ± 1.9 (n=20) |
| CLIP zero-shot | 43.5 (no labelled images) |  |  |  |

Paired comparison: Fine-tuning minus baseline on the same support sets (mean ± std of the per-seed difference, and how many seeds it wins).

| Baseline | K | Difference (points) | Wins |
| --- | --- | --- | --- |
| ProtoNet | 1 | -1.1 ± 3.6 | 5 / 10 |
| ProtoNet | 5 | +2.9 ± 1.4 | 10 / 10 |
| ProtoNet | 10 | +3.4 ± 1.2 | 10 / 10 |
| Linear probe | 1 | -0.9 ± 3.7 | 4 / 10 |
| Linear probe | 5 | +1.4 ± 1.4 | 8 / 10 |
| Linear probe | 10 | +1.2 ± 1.1 | 9 / 10 |

Paired comparison: ProtoNet + soft k-means minus baseline on the same support sets (mean ± std of the per-seed difference, and how many seeds it wins).

| Baseline | K | Difference (points) | Wins |
| --- | --- | --- | --- |
| ProtoNet | 1 | +9.7 ± 5.4 | 19 / 20 |
| ProtoNet | 5 | +3.1 ± 1.5 | 20 / 20 |
| ProtoNet | 10 | +0.1 ± 1.1 | 9 / 20 |

Paired comparison: ProtoNet + soft k-means (transductive) minus baseline on the same support sets (mean ± std of the per-seed difference, and how many seeds it wins).

| Baseline | K | Difference (points) | Wins |
| --- | --- | --- | --- |
| ProtoNet | 1 | +9.9 ± 5.2 | 20 / 20 |
| ProtoNet | 5 | +2.8 ± 1.4 | 19 / 20 |
| ProtoNet | 10 | +0.4 ± 1.1 | 10 / 20 |

Paired comparison: Linear probe + pseudo-labels minus baseline on the same support sets (mean ± std of the per-seed difference, and how many seeds it wins).

| Baseline | K | Difference (points) | Wins |
| --- | --- | --- | --- |
| Linear probe | 1 | +8.4 ± 5.7 | 19 / 20 |
| Linear probe | 5 | +0.3 ± 1.2 | 12 / 20 |
| Linear probe | 10 | -0.5 ± 1.1 | 7 / 20 |

Paired comparison: ProtoNet + rotation-avg prototypes minus baseline on the same support sets (mean ± std of the per-seed difference, and how many seeds it wins).

| Baseline | K | Difference (points) | Wins |
| --- | --- | --- | --- |
| ProtoNet | 1 | +1.1 ± 2.3 | 14 / 20 |
| ProtoNet | 5 | +1.1 ± 0.6 | 19 / 20 |
| ProtoNet | 10 | +0.7 ± 0.5 | 19 / 20 |

Paired comparison: ProtoNet + rotation-avg + TTA minus baseline on the same support sets (mean ± std of the per-seed difference, and how many seeds it wins).

| Baseline | K | Difference (points) | Wins |
| --- | --- | --- | --- |
| ProtoNet | 1 | +2.4 ± 2.5 | 16 / 20 |
| ProtoNet | 5 | +2.6 ± 0.5 | 20 / 20 |
| ProtoNet | 10 | +2.2 ± 0.6 | 20 / 20 |

Paired comparison: Linear probe + rotation-avg + TTA minus baseline on the same support sets (mean ± std of the per-seed difference, and how many seeds it wins).

| Baseline | K | Difference (points) | Wins |
| --- | --- | --- | --- |
| Linear probe | 1 | +2.9 ± 2.1 | 19 / 20 |
| Linear probe | 5 | +3.0 ± 0.5 | 20 / 20 |
| Linear probe | 10 | +2.7 ± 0.9 | 20 / 20 |

Paired comparison: Fine-tuning + TTA minus baseline on the same support sets (mean ± std of the per-seed difference, and how many seeds it wins).

| Baseline | K | Difference (points) | Wins |
| --- | --- | --- | --- |
| Fine-tuning | 5 | +1.4 ± 0.4 | 5 / 5 |

Paired comparison: ProtoNet + rotation-avg + soft k-means minus baseline on the same support sets (mean ± std of the per-seed difference, and how many seeds it wins).

| Baseline | K | Difference (points) | Wins |
| --- | --- | --- | --- |
| ProtoNet | 1 | +13.3 ± 7.5 | 19 / 20 |
| ProtoNet | 5 | +4.7 ± 1.6 | 20 / 20 |
| ProtoNet | 10 | +1.7 ± 1.2 | 18 / 20 |

Paired comparison: Linear probe + rotation-avg + pseudo-labels minus baseline on the same support sets (mean ± std of the per-seed difference, and how many seeds it wins).

| Baseline | K | Difference (points) | Wins |
| --- | --- | --- | --- |
| Linear probe | 1 | +11.7 ± 6.3 | 20 / 20 |
| Linear probe | 5 | +3.0 ± 1.7 | 20 / 20 |
| Linear probe | 10 | +1.6 ± 1.1 | 19 / 20 |
