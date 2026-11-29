# 01. Data pipeline

Code: [`src/fewshot_eurosat/data.py`](../src/fewshot_eurosat/data.py) · Tests: [`tests/test_data.py`](../tests/test_data.py) · Figure: `python scripts/show_dataset.py`

![EuroSAT examples](../results/figures/eurosat_examples.png)

## The dataset

EuroSAT is 27,000 small image patches (64 x 64 pixels) cut from **Sentinel-2** satellite images over
34 European countries. Each pixel covers about 10 m on the ground, so one patch is roughly 640 m x 640 m.
Every patch has one of 10 land-use labels: AnnualCrop, Forest, HerbaceousVegetation, Highway,
Industrial, Pasture, PermanentCrop, Residential, River, SeaLake.

Sentinel-2 actually records 13 spectral bands (including infrared). We use the **RGB** version
because our backbone (ResNet18) was pretrained on ordinary RGB photos.

The classes are not perfectly balanced: Pasture has 2,000 images, most others 2,500 or 3,000.
Looking at the figure above, you can already guess the hard cases: Pasture, HerbaceousVegetation,
AnnualCrop and PermanentCrop are all "green fields seen from above".

## The question "few-shot" asks

Normally you train on thousands of labelled images. In a **10-way K-shot** task you get only
**K labelled images for each of the 10 classes** (the *support set*), and you must classify new
images (the *query set*, here our test set). We try K = 1, 5 and 10, so the model sees 10, 50 or 100
labelled images in total.

This matters in practice: for an insurer, labelling a new type of damage or a new land category
by hand is expensive, so a method that works from a handful of examples is valuable.

## The protocol (and why)

1. **One fixed test set.** We split the data once, with a fixed seed, into 80 % *pool* (21,600 images)
   and 20 % *test* (5,400 images). The split is **stratified**: every class keeps the same proportion
   in both parts (for example AnnualCrop 2,400 / 600). Because the test set never changes, any
   difference between two methods comes from the methods, not from easier or harder test images.
2. **Many random support sets.** For each run we draw K images per class *from the pool only*
   (`sample_support`). With K = 1, the result depends heavily on which single image you got: a
   blurry, unusual River image makes a bad example. So we repeat each experiment with many seeds and
   report **mean ± standard deviation**. The std is a result in itself: it shows how *reliable* a
   method is when labels are scarce.
3. **No leakage.** Support images always come from the pool, so the model never sees a test image
   during training. The unit tests check this explicitly.

## Preprocessing

- **Resize 64 -> 224 px.** ResNet18 learned its filters on 224 px ImageNet photos. A 64 px input still
  works, but after 5 downsampling stages the final feature map is only 2 x 2, which throws away
  detail. Upscaling costs compute but usually gains accuracy.
- **Normalise with ImageNet mean/std.** The pretrained weights expect inputs with these statistics;
  feeding differently scaled numbers would shift every activation.
- **Augmentation (training only):** random horizontal/vertical flips and rotations by 0, 90, 180 or
  270 degrees. A satellite image has no natural "up", so a rotated forest is still a forest. With only
  10 images per class, augmentation is a cheap way to show the model more variety. The test set is
  never augmented, so scores stay deterministic.

`EuroSATSubset` exists because PyTorch's built-in `Subset` cannot give a different transform to the
support set (augmented) and the test set (plain).

## Interview soundbite

> "I fixed one stratified test set of 5,400 images and, for each K, drew many random support sets
> from the remaining pool. That separates the effect of the method from the luck of which K images
> were labelled, and the standard deviation tells me how stable each method is."
