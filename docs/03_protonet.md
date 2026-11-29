# 03. Prototypical classifier

Code: [`src/fewshot_eurosat/protonet.py`](../src/fewshot_eurosat/protonet.py) · Tests: [`tests/test_protonet.py`](../tests/test_protonet.py) · Ablation: `python scripts/protonet_ablation.py`

## The idea in three steps

1. **Embed** every support image with the frozen backbone (512 numbers each; already cached in T2).
2. **Average** the embeddings of each class. That average is the class **prototype**: one point in
   512-d space that stands for "a typical Forest", "a typical River", and so on. With K = 5 we get
   10 prototypes, each the mean of 5 embeddings.
3. **Classify** a test image by embedding it and picking the **nearest prototype**.

```
support (K per class) --backbone--> embeddings --mean per class--> 10 prototypes
test image             --backbone--> embedding --nearest prototype--> label
```

There are no weights to train, so there is nothing to overfit. That is the key reason this works
with 1 to 10 labelled images, where fine-tuning millions of weights is risky.

## Why averaging works

Each support embedding = "the true class signal" + "noise specific to that image" (lighting, season,
a road crossing a field). Averaging K embeddings keeps the shared signal and cancels part of the noise,
so the prototype gets more reliable as K grows. You can see it in the numbers below: the jump from
K = 1 to K = 5 is large (+21 points), from 5 to 10 much smaller (+4): diminishing returns, as with any
average.

## Distance, scores and the original paper

`prototype_logits` returns one score per class for each query:

- **Euclidean:** score = minus the squared distance. Closer means a higher score.
- **Cosine:** score = cosine similarity, the angle between the two vectors, ignoring their length.

A softmax over these scores gives probabilities. In the original paper (Snell et al., 2017) this
softmax feeds a cross-entropy loss used to **train the encoder episodically**: thousands of small
fake few-shot tasks built from *other* classes. We cannot do that honestly here: EuroSAT has only
10 classes and all of them are our test classes. So we keep the ImageNet encoder frozen. This
training-free version is known as **SimpleShot** (Wang et al., 2019), and it is a well-known strong
baseline. This distinction matters when comparing with published ProtoNet results.

## L2 normalisation: a small trick that matters

`l2_normalize=True` rescales every embedding to length 1 before averaging and comparing. Some images
produce "louder" embeddings (larger values overall) than others. Without normalisation a loud image
dominates the class average and distances mostly measure loudness, not content.

Results on the fixed 5,400-image test set, mean ± std over 20 random support sets (accuracy %):

| Metric | L2 normalise | K = 1 | K = 5 | K = 10 |
| --- | --- | --- | --- | --- |
| Euclidean | no | 50.8 ± 5.5 | 75.3 ± 1.7 | 79.6 ± 1.1 |
| Euclidean | yes | **56.4 ± 5.6** | **77.3 ± 1.6** | **81.1 ± 1.2** |
| Cosine | no | 56.4 ± 5.6 | 77.4 ± 1.5 | 81.2 ± 1.1 |
| Cosine | yes | 56.4 ± 5.6 | 77.3 ± 1.5 | 81.1 ± 1.2 |

How to read it:

- Normalising gives Euclidean distance **+5.6 points at K = 1**, for free.
- Once vectors have length 1, Euclidean and cosine are almost equivalent (for unit vectors,
  squared distance = 2 - 2 x cosine), which is why the last three rows match. We use
  **Euclidean + L2 normalisation** as the default.
- Random guessing is 10 %. With **one** labelled image per class we already get 56 %, and 81 % with ten.
- The std shrinks from about 5.6 at K = 1 to about 1.2 at K = 10: with one image, *which* image you
  get matters a lot.

Possible improvement, not done yet: subtract the mean embedding of the (unlabelled) pool before
normalising ("CL2N" in the SimpleShot paper).

## Summary

> My prototypical classifier has no trainable parameters: a class prototype is the mean of its K
> L2-normalised ResNet18 embeddings, and a test image takes the label of the closest prototype. With
> one labelled image per class it reaches 56 % on 10 classes, and 81 % with ten. L2 normalisation
> alone was worth more than 5 points at one shot.
