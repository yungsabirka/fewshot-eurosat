# 04. Fine-tuning and the linear probe

Code: [`src/fewshot_eurosat/finetune.py`](../src/fewshot_eurosat/finetune.py), [`src/fewshot_eurosat/linear_probe.py`](../src/fewshot_eurosat/linear_probe.py) · Tests: [`tests/test_finetune.py`](../tests/test_finetune.py) · Tuning: `python scripts/tune_finetune.py`, `python scripts/tune_linear_probe.py`

We now have three methods, from "learn nothing" to "learn everything":

| Method | What is trained on the K x 10 support images | Trainable numbers |
| --- | --- | --- |
| ProtoNet (T3) | nothing, prototypes are averages | 0 |
| Linear probe | a logistic regression on the frozen 512-d embeddings | 5,130 |
| Full fine-tuning | every weight of ResNet18, plus a new 10-class head | about 11.2 million |

## The training loop, step by step

`finetune_resnet18` repeats these five lines 100 times (see the numbered comments in the code):

1. **Forward pass:** run a batch of support images through the network to get 10 scores per image,
   and measure how wrong they are with the **cross-entropy loss**.
2. **Zero the gradients:** PyTorch *adds* new gradients to old ones, so we clear them first.
3. **Backward pass** (`loss.backward()`): autograd computes, for every weight, how the loss would
   change if that weight moved a little (the gradient).
4. **Optimizer step:** AdamW moves every weight a small step against its gradient.
5. **Scheduler step:** the cosine schedule lowers the learning rate smoothly towards 0, so the last
   updates are gentle.

We train for a fixed **100 steps** whatever K is. With K = 1 that is 10 images seen 100 times each,
but every time with a different random flip or rotation (augmentation from T1).

## Tricks against overfitting

Eleven million weights and ten images is a recipe for **overfitting**: the network can simply memorise
the support set. What keeps it under control:

- **Two learning rates.** The new head starts random and must learn fast (lr 1e-3). The pretrained
  backbone already knows useful features and should only be nudged (lr 1e-5, 100 times smaller).
- **Frozen BatchNorm** (`freeze_batchnorm`). In training mode BatchNorm normalises each layer with the
  mean and variance of the *current batch*. With 10 images those statistics are noisy, and they also
  overwrite the ImageNet statistics that the pretrained weights rely on. Keeping BatchNorm in eval mode
  while the rest trains avoids both problems.
- **Weight decay**, **augmentation** and a **short budget** (100 steps).
- **Mixed precision** (`torch.autocast` + `GradScaler`) only for speed: the RTX 2060 computes much
  faster in 16-bit floats. The scaler multiplies the loss before backward so tiny gradients do not
  round to zero in 16-bit.

## Choosing hyperparameters without cheating

In a real few-shot problem you do not have a big labelled validation set. Here we do have plenty of
images, but **we never look at the test set to choose settings**; otherwise the test score would be
optimistically biased. Instead `make_validation_split` takes 2,000 images out of the pool, support
sets are drawn from the rest of the pool, and settings are compared on those 2,000.

Validation accuracy (%), mean ± std over 3 support sets, each row changes one thing from the default
(100 steps, backbone lr 1e-5, frozen BatchNorm):

| Setting | K = 1 | K = 5 | K = 10 |
| --- | --- | --- | --- |
| **default (backbone lr 1e-5)** | **62.8 ± 0.9** | **83.7 ± 1.5** | 85.0 ± 0.5 |
| backbone lr 3e-5 | 57.1 ± 3.5 | 82.9 ± 1.3 | 86.5 ± 0.3 |
| backbone lr 1e-4 | 52.7 ± 4.3 | 81.7 ± 1.8 | 86.6 ± 1.0 |
| backbone lr 1e-3 | 16.4 ± 7.8 | 27.1 ± 6.5 | 14.5 ± 3.7 |
| BatchNorm not frozen | 54.0 ± 4.4 | 77.7 ± 1.4 | 80.9 ± 1.2 |
| 200 steps | 63.3 ± 0.7 | 83.8 ± 2.0 | 86.1 ± 0.5 |

What this teaches:

- **The fewer labels, the less you should move the backbone.** At K = 1 the smallest backbone learning
  rate wins by 10 points; at K = 10 a larger one is slightly better. We keep one setting for all K and
  pick the best average (1e-5).
- **A too-large learning rate destroys the pretrained features** (1e-3: close to random guessing,
  10 %). This is sometimes called *catastrophic forgetting*.
- **Unfrozen BatchNorm costs 5 to 9 points.** A concrete, explainable effect.
- 200 steps is not clearly better than 100 (differences are within one std) and costs twice as much,
  so we keep 100.

Each run takes about 10 seconds: 4 to 8 s of training (support images are kept in memory) and a few
seconds to score the evaluation images.

## Linear probe

`evaluate_linear_probe` fits scikit-learn's `LogisticRegression` on the cached, L2-normalised
embeddings. It is "fine-tuning only the head", but solved directly instead of with SGD, so one run
takes milliseconds. Its only setting, the inverse regularisation strength C, was chosen the same way on
the validation split: C = 10 (C = 0.1 to 100 tried; 10 and 100 tie).

## Interview soundbite

> "For fine-tuning I used two learning rates, 1e-3 for the new head and 1e-5 for the pretrained body,
> kept BatchNorm frozen because batch statistics from 10 images are meaningless, and tuned on a
> validation split carved from the training pool, never on the test set. The tuning showed a clear
> pattern: the fewer labels you have, the less you should move the pretrained weights."
