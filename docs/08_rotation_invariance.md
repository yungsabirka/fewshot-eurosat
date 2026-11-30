# 08. Highway vs River: error analysis and rotation-invariant embeddings

Code: `DIHEDRAL_VIEWS`, `extract_dihedral_features` in [`features.py`](../src/fewshot_eurosat/features.py), `predict_with_tta` in [`finetune.py`](../src/fewshot_eurosat/finetune.py) · Tests: [`tests/test_rotation.py`](../tests/test_rotation.py) · Scripts: `python scripts/error_analysis.py`, `python scripts/extract_features.py --dihedral`, `python scripts/run_rotation_invariance.py`

## Step 1: look at the mistakes

The most confused pairs for ProtoNet at K = 5 (% of the true class, over all 20 draws,
`results/top_confusions.csv`):

| True class | Predicted | % |
| --- | --- | --- |
| River | Highway | 19.4 |
| Highway | River | 16.4 |
| Residential | HerbaceousVegetation | 11.2 |
| River | Pasture | 11.0 |
| PermanentCrop | HerbaceousVegetation | 9.3 |

![Highway and River mistakes](../results/figures/highway_river_errors.png)

What the gallery shows (one support set, seed 0):

- The 5 labelled highways mostly run top-left to bottom-right, the 5 labelled rivers mostly bottom-left
  to top-right. Several mistakes are lines in the "wrong" direction for their class: a direction
  effect, as suspected.
- But other mistakes have nothing to do with direction: a highway running through dark forest looks
  like a dark river; one "Highway" image contains a river, and one "River" image has a road along the
  bank. Some errors are **label ambiguity**: both things are in the picture.

## Step 2: make the embedding ignore rotation

Each image is embedded in its 8 versions (rotations by 0, 90, 180 and 270 degrees, each with and
without a mirror flip: the 8 symmetries of a square) and the 8 embeddings are averaged. An image and
any rotated or mirrored copy have the same 8 versions, so their averaged embedding is identical (the
unit test checks exactly this). The rotations are done on the GPU with `torch.rot90` and `torch.flip`
on the batch, so the images are read from disk only once. All 27,000 images took about 8 minutes,
then were cached.

Two ways to use it:

- **Rotation-averaged prototypes:** only the labelled images use the averaged embedding.
- **+ test-time augmentation (TTA):** the test images use it too.

## Results

Paired with v1.0 on the same support sets (accuracy %, gain, and number of draws won):

| Method | K = 1 | K = 5 | K = 10 |
| --- | --- | --- | --- |
| ProtoNet (v1.0) | 56.4 | 77.3 | 81.1 |
| + rotation-averaged prototypes | 57.6 (+1.1, 14/20) | 78.3 (+1.1, 19/20) | 81.8 (+0.7, 19/20) |
| + rotation-averaged prototypes and TTA | 58.8 (+2.4, 16/20) | 79.8 (+2.6, 20/20) | 83.3 (+2.2, 20/20) |
| Linear probe (v1.0) | 57.0 | 78.9 | 83.4 |
| Linear probe, rotation-averaged + TTA | 59.9 (+2.9, 19/20) | **81.9** (+3.0, 20/20) | **86.2** (+2.7, 20/20) |
| Fine-tuning + TTA (same trained models, 5 draws) | | 82.2 (+1.4, 5/5) | |

- **A consistent gain of 2 to 3 points**, for every method and every K, almost always on every draw.
- **Using it on both sides matters:** averaging only the prototypes gives half the gain. A test image
  must be described the same way as the prototypes it is compared with.
- **The linear probe on rotation-averaged features (86.2 % at K = 10) now beats v1.0 full fine-tuning
  (84.9 %)** while training only a logistic regression.
- Fine-tuning gains less from TTA (+1.4) because it already saw rotations as training augmentation.

![Per-class before and after](../results/figures/per_class_rotation.png)

## Did it fix Highway vs River?

Partly, and in an informative way (ProtoNet, K = 5):

| | v1.0 | rotation-averaged + TTA |
| --- | --- | --- |
| River accuracy | 61.4 % | **69.4 %** |
| River called Highway | 19.4 % | 15.9 % |
| Highway accuracy | 55.8 % | 59.3 % |
| Highway called River | 16.4 % | 16.6 % |

- **River improves most of all classes (+8 points)**, and River -> Highway errors drop by a fifth.
  Direction really was part of the problem.
- **Highway -> River errors do not change at all.** Those mistakes are not about direction. They come
  from look-alike surroundings and from images that contain both a road and water, as the gallery shows.
- Every class except Forest improves. Forest stays flat: it has no orientation to begin with.

The remaining Highway/River confusion is a **spectral** problem, not a geometric one. Water absorbs
near-infrared light strongly and asphalt does not, so the 13-band EuroSAT (or a simple water index
such as NDWI) would very likely separate them. That is the natural next step.

## Summary

> Error analysis showed two kinds of Highway/River mistakes: lines in the "wrong" direction and
> genuinely ambiguous images. Averaging embeddings over the 8 rotations and flips of each image, for
> both prototypes and test images, added 2 to 3 points to every method and lifted River accuracy by
> 8 points, but it left the Highway-to-River errors untouched, which points to spectral rather than
> geometric information as the fix.
