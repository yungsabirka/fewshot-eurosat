# Few-shot land-use classification on EuroSAT

How well can we classify satellite images when only **1, 5 or 10 labelled examples per class** are
available? This project compares, on the [EuroSAT](https://github.com/phelber/EuroSAT) RGB dataset
(27,000 Sentinel-2 patches, 64 x 64 px, 10 land-use classes):

- **Prototypical classifier**: frozen ImageNet ResNet18 embeddings, one prototype (mean embedding)
  per class, nearest-prototype prediction. No training.
- **Linear probe**: logistic regression on the same frozen embeddings.
- **Full fine-tuning** of the ImageNet ResNet18 on the few labelled images.
- **CLIP** (ViT-B/32): zero-shot classification from text prompts, CLIP embeddings as a ProtoNet
  backbone, and text-to-image search.

Every setting is repeated over many random draws of the labelled images (shared seeds across methods)
and scored on one fixed, stratified test set of 5,400 images.

![Accuracy vs number of labelled images](results/figures/accuracy_vs_k.png)

## Results

Test accuracy (%), mean ± std over random support sets (20 per K, 10 for fine-tuning). Random
guessing is 10 %.

| Method | K = 0 | K = 1 | K = 5 | K = 10 |
| --- | --- | --- | --- | --- |
| ProtoNet (ResNet18, no training) | | 56.4 ± 5.8 | 77.3 ± 1.6 | 81.1 ± 1.2 |
| Linear probe (ResNet18) | | **57.0 ± 5.7** | 78.9 ± 1.6 | 83.4 ± 1.2 |
| Full fine-tuning (ResNet18) | | 55.6 ± 4.8 | **80.6 ± 1.7** | **84.9 ± 1.5** |
| ProtoNet (CLIP ViT-B/32) | | 49.6 ± 6.2 | 69.6 ± 2.3 | 73.9 ± 1.9 |
| CLIP zero-shot (text prompts only) | 43.5 | | | |

Key findings:

1. **With one image per class, all ResNet18 methods tie** (about 56 %): extra trainable parameters
   cannot help without data. From **5 images on, fine-tuning wins on every one of the 10 paired support
   sets** (+2.9 points over ProtoNet at K = 5, +3.4 at K = 10).
2. **The fewer labels, the gentler the fine-tuning.** On a validation split, a backbone learning rate
   of 1e-5 beat 1e-4 by 10 points at K = 1, while 1e-3 destroyed the pretrained features (15 to 27 %).
   Freezing BatchNorm statistics was worth 4 to 9 points.
3. **A bigger foundation model is not automatically better.** CLIP embeddings were 7 points worse
   than ImageNet ResNet18 for few-shot classification here, and zero-shot CLIP fails on agricultural
   classes whose names are jargon (HerbaceousVegetation 0 %). CLIP is, however, excellent for
   **text-to-image search**.
4. Remaining errors are physically sensible: **Highway vs River** (thin lines across a landscape) and
   **crop types**. Near-infrared bands from the multispectral EuroSAT would likely fix many of them.

| Confusions at K = 5 | CLIP text-to-image search |
| --- | --- |
| ![Confusion matrices](results/figures/confusion_k5.png) | ![CLIP search](results/figures/clip_search.png) |

## v1.1: using unlabelled images and rotation invariance

![v1.1 accuracy vs K](results/figures/accuracy_vs_k_v11.png)

Two additions, both training-free and run on cached embeddings:

- **Unlabelled images** ([docs/07](docs/07_unlabelled_images.md)): soft k-means refinement of the
  prototypes with the 21,600 unlabelled pool images, and pseudo-labelling for the linear probe.
- **Rotation invariance** ([docs/08](docs/08_rotation_invariance.md)): each embedding is averaged over
  the 8 rotations/flips of its image, for both prototypes and test images (test-time augmentation).

| Method (test accuracy %, mean ± std, 20 support sets) | K = 1 | K = 5 | K = 10 |
| --- | --- | --- | --- |
| ProtoNet (v1.0) | 56.4 ± 5.8 | 77.3 ± 1.6 | 81.1 ± 1.2 |
| ProtoNet + soft k-means | 66.1 ± 9.2 | 80.4 ± 0.8 | 81.3 ± 0.5 |
| ProtoNet + rotation averaging + TTA | 58.8 ± 5.1 | 79.8 ± 1.6 | 83.3 ± 1.2 |
| **ProtoNet + rotation averaging + soft k-means** | **69.8 ± 8.4** | 82.0 ± 0.8 | 82.8 ± 0.3 |
| Linear probe + rotation averaging + TTA | 59.9 ± 5.0 | 81.9 ± 1.7 | **86.2 ± 1.0** |
| Linear probe + rotation averaging + pseudo-labels | 68.6 ± 6.4 | 81.9 ± 1.1 | 85.1 ± 0.9 |
| Fine-tuning + TTA (5 support sets) | | **82.2 ± 2.2** | |

Key findings:

1. **Unlabelled images help most when labels are scarcest:** +9.7 points at K = 1 for ProtoNet
   (better on 19 of 20 draws), +3.1 at K = 5, nothing at K = 10. Using the test images instead of the
   pool (transductive) gives no extra benefit.
2. **Rotation averaging adds 2 to 3 points to every method at every K**, almost always on every draw,
   and lifts River accuracy by 8 points. It does not reduce Highway -> River errors, which come from
   look-alike surroundings and ambiguous images, not from direction.
3. **The two ideas stack:** with one labelled image per class, accuracy goes from 56.4 % to 69.8 %
   (+13.3 points) without any training, and a linear probe on rotation-averaged features (86.2 %) beats
   v1.0 full fine-tuning (84.9 %) at K = 10.

| Highway/River mistakes (ProtoNet, K = 5) | Per-class effect of rotation averaging |
| --- | --- |
| ![Highway and River errors](results/figures/highway_river_errors.png) | ![Per-class before and after](results/figures/per_class_rotation.png) |

## v1.2: training the body on some classes, testing on new ones

![v1.2 novel classes](results/figures/novel_classes.png)

The original Prototypical Networks train the embedding network on "base" classes and test on "novel"
classes it never saw. v1.2 splits EuroSAT into two groups of 5 classes, trains the body on one group
(supervised classification, or ProtoNet episodes) and tests 5-way ProtoNet on the other group, in both
directions ([docs/09](docs/09_novel_classes.md)).

| 5-way accuracy on never-trained classes (%) | K = 1 | K = 5 | K = 10 |
| --- | --- | --- | --- |
| **ImageNet body, frozen** | **71.7** | **87.9** | **90.3** |
| Body trained on the other 5 classes, supervised | 66.4 | 81.3 | 84.2 |
| Body trained on the other 5 classes, episodic | 62.8 | 78.1 | 80.2 |

**Training on 5 classes made the embeddings worse for new classes** (by up to 16 points), and a 10 times
gentler learning rate only reduced the damage. With so few base classes the features specialise; the
general ImageNet features transfer better. This agrees with Tian et al. (2020), "a good embedding is all
you need".

## How it works

Each part has a short explanation page in [`docs/`](docs):

1. [Data pipeline and few-shot protocol](docs/01_data.md): fixed stratified test split, seeded K-shot
   sampler, augmentation.
2. [Backbone and feature cache](docs/02_backbone_features.md): ResNet18 embeddings computed once,
   t-SNE view.
3. [Prototypical classifier](docs/03_protonet.md): prototypes, distances, L2 normalisation ablation.
4. [Fine-tuning and linear probe](docs/04_finetune.md): training loop, overfitting controls,
   hyperparameters chosen on a validation split (never the test set).
5. [Experiments and results](docs/05_experiments.md): repeated draws, paired comparison, confusion
   matrices.
6. [CLIP](docs/06_clip.md): zero-shot, CLIP as a backbone, text-to-image search.
7. [Unlabelled images](docs/07_unlabelled_images.md): soft k-means prototypes and pseudo-labelling.
8. [Highway vs River and rotation invariance](docs/08_rotation_invariance.md): error analysis,
   rotation-averaged embeddings, test-time augmentation.
9. [Classes the network never trained on](docs/09_novel_classes.md): base/novel class split,
   supervised vs episodic training of the body.

## Reproduce

Developed with Python 3.12, PyTorch 2.11 (CUDA 12.8) on an RTX 2060 (6 GB).

```bash
python -m venv .venv
# activate it, then install PyTorch for your CUDA version (https://pytorch.org/get-started/locally/)
pip install -r requirements.txt
pip install -e .
```

Download the data once: `python -c "from fewshot_eurosat.data import load_eurosat; load_eurosat(download=True)"`.
The ResNet18 and CLIP weights are downloaded automatically on first use (CLIP code runs with
`HF_HUB_OFFLINE=1` by default, so set `HF_HUB_OFFLINE=0` for the first run).

| Step | Command | Time (RTX 2060) |
| --- | --- | --- |
| Look at the data | `python scripts/show_dataset.py` | seconds |
| Cache ResNet18 embeddings | `python scripts/extract_features.py` | about 1 min |
| t-SNE of embeddings | `python scripts/plot_embeddings.py` | about 30 s |
| ProtoNet ablation | `python scripts/protonet_ablation.py` | seconds |
| Tune on validation split | `python scripts/tune_linear_probe.py`, `python scripts/tune_finetune.py` | about 10 min |
| Main experiments | `python scripts/run_experiments.py` | about 10 min |
| CLIP experiments | `python scripts/run_clip.py` | about 2 min |
| Unlabelled images (v1.1) | `python scripts/tune_semi_supervised.py`, `python scripts/run_semi_supervised.py` | about 4 min |
| Rotation averaging (v1.1) | `python scripts/extract_features.py --dihedral`, `python scripts/error_analysis.py`, `python scripts/run_rotation_invariance.py` | about 15 min |
| Both combined (v1.1) | `python scripts/run_combined.py` | about 2 min |
| New classes (v1.2) | `python scripts/run_novel_classes.py` | about 15 min |
| Figures and tables | `python scripts/make_figures.py`, `python scripts/clip_search.py` | seconds |
| Unit tests | `pytest` | about 10 s |

## Project layout

```
src/fewshot_eurosat/
    data.py          dataset, fixed test split, K-shot sampler, transforms
    models.py        ResNet18 backbone / classifier
    features.py      one-time embedding extraction and cache (plain and rotation-averaged)
    protonet.py      prototypical classifier
    linear_probe.py  logistic regression on embeddings
    finetune.py      full fine-tuning loop and evaluation
    clip.py          CLIP zero-shot, embeddings, text search
    semi_supervised.py  soft k-means prototypes and pseudo-labelling
    novel_classes.py    base/novel class split, supervised and episodic body training
scripts/             experiment entry points (see table above)
tests/               pytest unit tests (no dataset or GPU needed, except one optional test)
results/             CSV results, summary table and figures
docs/                explanation of each part
```

## Limitations and next steps

- RGB only; the 13-band multispectral EuroSAT (with near-infrared) would separate water, roads and
  vegetation much better.
- The main ProtoNet encoder is not meta-trained (all 10 classes are test classes), so it is the
  "SimpleShot" variant of Prototypical Networks. v1.2 tests meta-training on a 5/5 class split, where it
  did not help.
- Fine-tuning hyperparameters were compared with only 3 validation draws per setting.
- The soft k-means and pseudo-labelling settings were tuned on plain embeddings and reused unchanged
  on rotation-averaged ones.
- Next ideas: near-infrared / water indices for Highway vs River, remote-sensing pretrained backbones
  (e.g. SatMAE, RemoteCLIP), and feature centring before normalisation.

## License

MIT
