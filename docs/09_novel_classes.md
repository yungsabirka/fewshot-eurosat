# 09. Few-shot on classes the network never trained on (v1.2)

Code: [`src/fewshot_eurosat/novel_classes.py`](../src/fewshot_eurosat/novel_classes.py) · Tests: [`tests/test_novel_classes.py`](../tests/test_novel_classes.py) · Script: `python scripts/run_novel_classes.py` (about 15 min on an RTX 2060)

![Novel classes](../results/figures/novel_classes.png)

## The question

The original Prototypical Networks train the embedding network on many "base" classes and test on
"novel" classes it never saw. In v1.0 we could not do that: all 10 EuroSAT classes were test classes.
v1.2 splits the classes in two groups and asks: **does training the body on 5 satellite classes give
better embeddings for 5 other satellite classes than the frozen ImageNet body?**

| Group | Classes |
| --- | --- |
| A | AnnualCrop, HerbaceousVegetation, Industrial, PermanentCrop, River |
| B | Forest, Highway, Pasture, Residential, SeaLake |

The body is trained on one group (all its pool images, about 10,800) and 5-way ProtoNet is tested on
the other group, with K = 1, 5, 10 and 20 random support sets. Then the groups are swapped. Training
never sees an image of a test class, and never sees a test image.

Two ways to train the body on the base group, both starting from ImageNet weights:

- **Supervised:** ordinary 5-class classification for 2 epochs, then the head is removed.
- **Episodic** (the original ProtoNet training): 400 small prototype games (5 classes, 5 labelled +
  10 query images each); the loss pulls every query towards its own class prototype.

Settings (body learning rate 1e-4, head 1e-3, AdamW, augmentation) were fixed in advance.

## Results

5-way test accuracy on the classes the body never trained on (%, mean over 20 support sets and both
directions). These numbers are 5-way, so they are higher than the 10-way numbers elsewhere and must not
be compared with them.

| Body used by ProtoNet | K = 1 | K = 5 | K = 10 |
| --- | --- | --- | --- |
| **ImageNet, frozen (v1.0 body)** | **71.7** | **87.9** | **90.3** |
| Trained on the other 5 classes, supervised | 66.4 | 81.3 | 84.2 |
| Trained on the other 5 classes, episodic | 62.8 | 78.1 | 80.2 |

By direction:

| Test classes | Body | K = 1 | K = 5 | K = 10 |
| --- | --- | --- | --- | --- |
| Group B | ImageNet, frozen | 74.9 | 90.3 | 91.8 |
| Group B | supervised on A | 76.1 | 87.6 | 89.4 |
| Group B | episodic on A | 73.3 | 85.3 | 86.0 |
| Group A | ImageNet, frozen | 68.6 | 85.6 | 88.7 |
| Group A | supervised on B | 56.6 | 75.1 | 79.0 |
| Group A | episodic on B | 52.3 | 70.8 | 74.5 |

**Training on 5 satellite classes made the embeddings worse for the 5 new classes**, in every setting
except one (supervised, group B, K = 1: +1.3 points). Paired on the same support sets, the frozen
ImageNet body won on 19 or 20 of 20 draws in every group A cell, and on 16 to 20 of 20 for group B at
K = 5 and 10. Only group B at K = 1 is a tie (ImageNet wins 7 and 12 of 20 draws).

## Sensitivity check

Chosen after seeing the result, so it is a check, not a tuned method: the same experiment with a
10 times smaller body learning rate (1e-5), `python scripts/run_novel_classes.py --lr-body 1e-5
--output novel_classes_gentle.csv`.

| Body (gentle training) | K = 1 | K = 5 | K = 10 |
| --- | --- | --- | --- |
| ImageNet, frozen | **71.7** | **87.9** | **90.3** |
| supervised on the other 5 | 68.7 | 85.3 | 88.1 |
| episodic on the other 5 | 68.1 | 83.7 | 86.6 |

Gentler training hurts less, but still never beats the frozen body. The pattern is monotonic: **the
more the body is adapted to the 5 training classes, the worse it does on the 5 new ones.**

## Why

- **The features become specialised.** To separate 5 classes, the network only needs a few
  distinctions (water vs forest vs buildings...). Training strengthens those and lets the others fade.
  The ImageNet features were learned from 1,000 classes and keep a much richer set of distinctions.
- **The damage depends on what the new classes need.** Training on group B (forest, highway, pasture,
  residential, sea) hurt group A most (-10 to -16 points): group A is about fine crop and vegetation
  textures, which group B never needed.
- **Episodic training hurt more than supervised.** With only 5 base classes, every episode is the same
  5-way task, so it overfits that exact task even faster.
- This matches the literature: Tian et al. (2020, "Rethinking Few-Shot Image Classification: a Good
  Embedding Is All You Need") showed that a good general embedding often beats meta-training, and
  meta-training works when it has many base classes (e.g. 64 in miniImageNet), not 5.

## What it means

With few classes to train on, **keep the general pretrained body and adapt only lightly** (v1.0
fine-tuning, v1.1 rotation averaging and soft k-means). To learn better satellite features, one needs
many more classes or a self-supervised model pretrained on large unlabelled satellite archives (e.g.
SatMAE, Prithvi), not 5 labelled classes.

## Summary

> I split EuroSAT into two groups of 5 classes, trained the body on one group, supervised or with
> ProtoNet episodes, and tested 5-way ProtoNet on the other group. Training on 5 classes made the
> embeddings worse for new classes in almost every case, more so with episodic training, and a
> 10 times gentler learning rate only reduced the damage. With so few base classes, the general
> ImageNet features transfer better than specialised ones.
