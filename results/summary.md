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
