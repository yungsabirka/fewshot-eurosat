# 02. Backbone and feature cache

Code: [`src/fewshot_eurosat/models.py`](../src/fewshot_eurosat/models.py), [`src/fewshot_eurosat/features.py`](../src/fewshot_eurosat/features.py) · Tests: [`tests/test_models.py`](../tests/test_models.py) · Scripts: `python scripts/extract_features.py`, `python scripts/plot_embeddings.py`

![t-SNE of embeddings](../results/figures/tsne_resnet18.png)

## Backbone, head, embedding

A classification CNN has two parts:

- the **backbone**: convolution layers that turn an image into a vector of numbers describing it;
- the **head**: one final linear layer that turns that vector into one score per class.

ResNet18's backbone ends with *global average pooling*: the last feature map (512 channels x 7 x 7
for a 224 px input) is averaged over space, giving **512 numbers per image**. That vector is the
**embedding**. The original head is a `Linear(512, 1000)` for the 1,000 ImageNet classes.

`build_resnet18()` loads the ImageNet weights and swaps the head:

| Call | Head | Used for |
| --- | --- | --- |
| `build_resnet18(num_classes=None)` | `nn.Identity()`, so the output is the 512-d embedding | ProtoNet, linear probe (T3, T4) |
| `build_resnet18(num_classes=10)` | new random `nn.Linear(512, 10)` | fine-tuning (T4) |

## Why reuse ImageNet weights for satellite images?

ImageNet photos are cats, cars and chairs, not fields seen from space. But the early and middle layers
learn generic things such as edges, textures, colour blobs and repeated patterns, and those are exactly
what separates a forest from a residential area. This is **transfer learning**: reuse what was learned
on 1.2 million labelled photos, because we have only 10 to 100 labelled satellite images.

## Frozen means: no training, same output every time

`build_feature_extractor()` puts the model in **eval mode** and sets `requires_grad=False` on every
weight:

- **eval mode** makes BatchNorm use its stored ImageNet statistics instead of the current batch's,
  and turns off dropout, so one image always gives the same embedding;
- **no gradients** means PyTorch does not keep the memory needed for backpropagation (we also wrap
  extraction in `torch.no_grad()`), so it is faster and lighter.

## The cache

Because the backbone is frozen, an image's embedding never changes. So `extract_features.py` runs the
network **once** over all 27,000 images (about 55 seconds on the RTX 2060) and saves a
`(27000, 512)` tensor to `cache/resnet18_224px.pt`. Row *i* is image *i* (the loader uses
`shuffle=False`), so the same indices from `make_test_split` and `sample_support` select embeddings
directly. After that, one ProtoNet run is just a mean and a distance matrix, which takes milliseconds.
That is what makes 20 seeds x 3 values of K practically free. The cache is in `.gitignore`: it is
derived data and can always be rebuilt.

## What the t-SNE picture says

t-SNE squeezes the 512-d embeddings into 2-D while trying to keep neighbours as neighbours. (Distances
between far-apart clusters in t-SNE are not meaningful; only "who is next to whom" is.)

- SeaLake, Industrial, Forest, AnnualCrop and Residential form clean, separate islands. **Before any
  training on EuroSAT**, the ImageNet features already group them.
- Highway and River overlap in the middle: both are "a thin line crossing a landscape".
- PermanentCrop is split into two groups and sits near AnnualCrop and HerbaceousVegetation.

So we expect a nearest-prototype classifier to work well even at K = 1 for the clean classes, and to
struggle on Highway/River and the vegetation/crop classes. T5's confusion matrix will check this.

## Interview soundbite

> "I froze an ImageNet ResNet18, removed its classifier head and cached a 512-d embedding for every
> image. A t-SNE of those embeddings already shows clear land-use clusters, which is why a
> training-free prototype classifier is a strong few-shot baseline."
