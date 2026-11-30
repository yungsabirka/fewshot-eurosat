# 07. Learning from unlabelled images

Code: [`src/fewshot_eurosat/semi_supervised.py`](../src/fewshot_eurosat/semi_supervised.py) · Tests: [`tests/test_semi_supervised.py`](../tests/test_semi_supervised.py) · Scripts: `python scripts/tune_semi_supervised.py`, `python scripts/run_semi_supervised.py`, then `python scripts/make_figures.py`

![Gain from unlabelled images](../results/figures/unlabelled_gain.png)

## The idea

With one labelled image per class, a prototype is that single image's embedding. If the image is
unusual, the prototype sits at the edge of its class cluster and the decision boundaries end up in the
wrong place. That is why v1.0 had a large spread at K = 1 (56.4 ± 5.8 %).

But we have about 21,600 pool images without labels. They still show *where the clusters are* in
embedding space (the t-SNE plot in [02](02_backbone_features.md)). Both methods here use that
information. Neither looks at the test set: the unlabelled images are the pool minus the support set.

## Method 1: soft k-means refinement of the prototypes

Starting from the normal prototypes, repeat 10 times:

1. **Soft-assign** every unlabelled embedding to the classes: weight = softmax over classes of
   (-squared distance / temperature). An image close to one prototype gives it almost all its weight;
   an image between two prototypes splits its weight.
2. **Re-average**: each prototype = weighted mean of its labelled embeddings (weight 1 each) and all
   unlabelled embeddings (their soft weight x 0.05).

This is k-means clustering, started from the labelled prototypes and with "soft" memberships (Ren et
al., 2018). The three settings were chosen on the validation split
(`results/semi_supervised_tuning.csv`):

- **temperature 0.02**: a small value, close to "hard" nearest-prototype assignment. Larger values
  (0.1) let every image pull on every prototype and drag the prototypes towards each other: with
  10 rounds, validation accuracy fell to 52 to 58 %.
- **10 rounds**, which is enough for the prototypes to settle.
- **unlabelled weight 0.05**: there are about 2,000 unlabelled images per class, so even at 0.05 they
  outweigh the K labelled ones. A weight of 1 was slightly worse at K = 5 and 10.

## Method 2: pseudo-labelling for the linear probe

Train the linear probe; label the unlabelled pool with it; for each class keep the most confident
50, then 100, 200 and 400 images over four rounds; retrain on labelled + pseudo-labelled images each
round. Taking the same number per class stops one class from taking over.

## Results on the test set

Paired with v1.0 on the same 20 support sets per K (accuracy %, and gain over the method without
unlabelled images):

| Method | K = 1 | K = 5 | K = 10 |
| --- | --- | --- | --- |
| ProtoNet (v1.0) | 56.4 ± 5.8 | 77.3 ± 1.6 | 81.1 ± 1.2 |
| ProtoNet + soft k-means | **66.1 ± 9.2** (+9.7, wins 19/20) | **80.4 ± 0.8** (+3.1, wins 20/20) | 81.3 ± 0.5 (+0.1) |
| ProtoNet + soft k-means, transductive | 66.4 (+9.9) | 80.1 (+2.8) | 81.5 (+0.4) |
| Linear probe (v1.0) | 57.0 ± 5.7 | 78.9 ± 1.6 | 83.4 ± 1.2 |
| Linear probe + pseudo-labels | 65.4 ± 8.4 (+8.4, wins 19/20) | 79.2 ± 1.4 (+0.3) | 82.9 ± 0.9 (-0.5) |

How many pseudo-labels are correct (we know the true labels, the model does not):

| | Round 1 | Round 2 | Round 3 | Round 4 |
| --- | --- | --- | --- | --- |
| K = 1 | 84.0 % | 84.4 % | 83.6 % | 82.4 % |
| K = 5 | 98.3 % | 98.4 % | 97.9 % | 96.9 % |
| K = 10 | 99.4 % | 99.4 % | 99.1 % | 98.4 % |

## What this shows

- **Unlabelled data helps most when labels are scarcest.** At K = 1 both methods add about 9 to 10
  points and win on 19 of 20 draws. The gain shrinks at K = 5 and disappears at K = 10.
- **Soft k-means with 5 labels per class (80.4 %) matches full fine-tuning (80.6 %)**, with no
  training at all and in milliseconds.
- **Using the test images (transductive) gives no extra benefit** over using the pool. That is
  reassuring: the honest version is as good as the one that peeks.
- **Why the gain fades at K = 10:** the prototypes are already near their centres, and the clusters
  of unlabelled images do not follow class boundaries exactly (Highway and River overlap), so pulling
  towards them can also pull in the wrong direction.
- **Why pseudo-labels stop helping even when they are 99 % correct:** the most confident images are
  the easy, typical ones far from any boundary. They teach the model what it already knows. The few
  wrong ones then cost a little. Confidence and usefulness are not the same thing.
- The spread at K = 1 grows (± 9 instead of ± 6) because the *size* of the gain depends on the draw
  (from 0 to +20 points), but it almost never hurts.

## Summary

> With one labelled image per class, refining the prototypes by soft k-means on 21,600 unlabelled
> images raised accuracy from 56 % to 66 %, winning on 19 of 20 draws, and with five labels it
> matched full fine-tuning without any training. Pseudo-labelling helped equally at one shot but not
> beyond, because its most confident pseudo-labels are the least informative ones.
