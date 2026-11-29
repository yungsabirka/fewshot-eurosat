# 05. Experiments and results

Scripts: `python scripts/run_experiments.py` (about 10 min on an RTX 2060), then `python scripts/make_figures.py` · Raw numbers: [`results/results.csv`](../results/results.csv) · Table: [`results/summary.md`](../results/summary.md)

![Accuracy vs K](../results/figures/accuracy_vs_k.png)

## The headline

On the fixed 5,400-image test set, test accuracy (%), mean ± std over random support sets:

| Method | K = 1 | K = 5 | K = 10 |
| --- | --- | --- | --- |
| ProtoNet (no training) | 56.4 ± 5.8 | 77.3 ± 1.6 | 81.1 ± 1.2 |
| Linear probe | **57.0 ± 5.7** | 78.9 ± 1.6 | 83.4 ± 1.2 |
| Full fine-tuning | 55.6 ± 4.8 | **80.6 ± 1.7** | **84.9 ± 1.5** |

ProtoNet and the linear probe use 20 support sets per K, fine-tuning 10 (it costs about 15 s per run
instead of milliseconds). Random guessing would score 10 %.

In one sentence: **with 1 labelled image per class the three methods are tied; from 5 images on,
fine-tuning wins by about 3 points over ProtoNet.**

## Why repeat with many seeds, and what the ± means

A single run would be misleading. With K = 1 the accuracy of the *same* method ranges over roughly
44 % to 66 % depending on which image per class was drawn. The **std** (standard deviation) measures
that spread: about 68 % of runs fall within mean ± 1 std. Notice it shrinks from about 5.5 points at
K = 1 to about 1.5 at K = 10. More labels make every method more stable, not only more accurate.

## A fairer comparison: paired differences

Because every method used the **same seeds**, seed 3 means the same support images for all methods.
So instead of comparing two noisy averages, we can subtract per seed and look at the differences
(this removes the "lucky draw" noise that both methods share):

| Fine-tuning minus | K = 1 | K = 5 | K = 10 |
| --- | --- | --- | --- |
| ProtoNet | -1.1 ± 3.6 (wins 5/10) | +2.9 ± 1.4 (wins 10/10) | +3.4 ± 1.2 (wins 10/10) |
| Linear probe | -0.9 ± 3.7 (wins 4/10) | +1.4 ± 1.4 (wins 8/10) | +1.2 ± 1.1 (wins 9/10) |

At K = 5 and 10 fine-tuning beats ProtoNet on **every single** support set: that is a real effect. At
K = 1 it is a coin flip.

## Why the ranking changes with K

- **K = 1:** there is almost no signal to learn from, so learning more parameters does not help.
  The prior knowledge in the ImageNet features is everything, and all three methods lean on it equally.
  Fine-tuning adds variance (random head, random augmentations, 11 M weights moving).
- **K = 5 to 10:** now there is enough signal to *adapt the features* to satellite images. ProtoNet
  cannot adapt anything; the linear probe can only re-weight the existing 512 features; fine-tuning can
  change the features themselves. More flexibility pays off once data allows it.

This is the classic **bias-variance trade-off**, and the practical rule that follows: with very few
labels use a training-free or very low-capacity method; as soon as you have a handful per class,
fine-tune gently.

## Where the errors go

![Confusion matrices](../results/figures/confusion_k5.png)

Each row is a true class, each column the predicted class, and the numbers are the % of that true class
(summed over all K = 5 runs). The diagonal is "correct".

- **Highway <-> River** is the biggest confusion (16 to 19 %). From 640 m up both are a thin line
  crossing a landscape, exactly the overlap we saw in the t-SNE plot (T2).
- **PermanentCrop** is the hardest class (66 to 70 %): orchards and vineyards look like other fields,
  and it leaks into AnnualCrop, HerbaceousVegetation and Highway.
- Fine-tuning helps most on **Residential** (72 % -> 86 %) and Pasture: classes where ImageNet
  features are less specific, and adapting the features pays off.
- Forest, Industrial and SeaLake are easy for every method.

Practical idea, not done here: Sentinel-2 has 13 bands. Near-infrared separates water from roads and
vegetation types very well, so using the multispectral version would likely fix most Highway/River and
crop confusions.

## Interview soundbite

> "I ran each method on 10 to 20 random support sets per K with shared seeds, so I could compare them
> pairwise. At one shot all methods tie at about 56 %; from five shots, fine-tuning wins on every single
> support set, reaching 85 % at ten shots versus 81 % for the training-free ProtoNet. The confusion
> matrix shows the remaining errors are physically sensible: highways vs rivers, and crop types."
