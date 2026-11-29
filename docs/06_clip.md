# 06. CLIP: zero-shot classification and text-to-image search

Code: [`src/fewshot_eurosat/clip.py`](../src/fewshot_eurosat/clip.py) · Tests: [`tests/test_clip.py`](../tests/test_clip.py) · Scripts: `python scripts/run_clip.py`, `python scripts/clip_search.py`

![CLIP search](../results/figures/clip_search.png)

## What CLIP is

CLIP (OpenAI, 2021) has two encoders: one for images (here a Vision Transformer, ViT-B/32) and one for
text. It was trained on 400 million (image, caption) pairs from the internet with a **contrastive**
objective: in a batch of N pairs, make each image's embedding most similar to *its own* caption and
dissimilar to the other N - 1 captions (the InfoNCE loss). The result is **one shared 512-d space**
where "a photo of a dog" lands near photos of dogs.

That shared space gives us three tools with no extra training.

## 1. Zero-shot classification (K = 0)

For each class we write sentences such as "a satellite photo of a river.", embed them with the text
encoder, and average four phrasings (*prompt ensembling*). An image is assigned to the class whose
text embedding is most similar (cosine similarity). **No labelled EuroSAT image is used at all.**

Result: **43.5 %** on the test set (random = 10 %). Very uneven per class:

| Strong | Weak |
| --- | --- |
| Residential 88 %, Industrial 79 % | HerbaceousVegetation 0 %, PermanentCrop 8 % |
| SeaLake 59 %, Highway 58 % | River 11 %, Pasture 16 % |

Classes with clear everyday words and distinctive shapes (buildings, roads, water) work; agricultural
jargon like "herbaceous vegetation" or "permanent crop" means little to a model trained on internet
captions. This is why zero-shot is a useful *starting point* but not a replacement for a few labels.

## 2. CLIP image embeddings as a ProtoNet backbone

Same ProtoNet as T3, but with CLIP image embeddings instead of ResNet18 ones:

| Backbone for ProtoNet | K = 1 | K = 5 | K = 10 |
| --- | --- | --- | --- |
| ImageNet ResNet18 | 56.4 ± 5.8 | 77.3 ± 1.6 | 81.1 ± 1.2 |
| CLIP ViT-B/32 | 49.6 ± 6.2 | 69.6 ± 2.3 | 73.9 ± 1.9 |

Surprising at first: the bigger, "smarter" model is 7 points *worse*. Plausible reasons to discuss:

- CLIP learned **semantic** features ("this is a city") from captions. Telling pasture from annual crop
  needs **texture** features, which a supervised CNN like ResNet18 captures well.
- ViT-B/32 cuts the image into 32 x 32 px patches. Our 64 px images upscaled to 224 px give only 7 x 7
  patches of blurry, interpolated content.
- Lesson: "bigger foundation model" is not automatically better for a niche domain. Always benchmark
  on your own data. (Remote-sensing-specific CLIP models such as RemoteCLIP would be the next thing
  to try.)

Zero-shot vs few-shot on the same CLIP features: 43.5 % with zero images, 49.6 % with one image per
class. One labelled example is worth more than a good prompt here.

## 3. Text-to-image search

`clip_search.py` embeds a free-text query and ranks all 5,400 test images by cosine similarity. The
figure above shows the top 6 for four queries, with each image's true label:

- "a river winding through fields", "a motorway interchange", "large warehouses and parking lots":
  **all top 6 are correct**, and they really match the description (meanders, cloverleaf junctions,
  big white roofs), not just the class.
- "a lake shore with a town" is harder: mostly rivers and one wrong forest image. The 64 px images
  rarely contain both a lake and a town.

Why this matters for an insurer: a large archive of satellite or aerial images can be searched with
plain language ("flooded fields", "buildings next to a river") without labelling anything first, for
example to find properties exposed to a risk.

## Interview soundbite

> "I also tried CLIP. Zero-shot, with only text prompts, it reached 43.5 %, strong on buildings and
> water and near zero on crop types whose names are jargon. As a ProtoNet backbone it was 7 points
> worse than the ImageNet ResNet18, which shows that a general foundation model is not automatically
> best for a specific domain. Where CLIP shines is text-to-image search: queries like 'motorway
> interchange' return exactly that, with no labels at all."
