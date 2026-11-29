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
   Freezing BatchNorm statistics was worth 5 to 9 points.
3. **A bigger foundation model is not automatically better.** CLIP embeddings were 7 points worse
   than ImageNet ResNet18 for few-shot classification here, and zero-shot CLIP fails on agricultural
   classes whose names are jargon (HerbaceousVegetation 0 %). CLIP is, however, excellent for
   **text-to-image search**.
4. Remaining errors are physically sensible: **Highway vs River** (thin lines across a landscape) and
   **crop types**. Near-infrared bands from the multispectral EuroSAT would likely fix many of them.

| Confusions at K = 5 | CLIP text-to-image search |
| --- | --- |
| ![Confusion matrices](results/figures/confusion_k5.png) | ![CLIP search](results/figures/clip_search.png) |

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
| Figures and tables | `python scripts/make_figures.py`, `python scripts/clip_search.py` | seconds |
| Unit tests | `pytest` | about 10 s |

## Project layout

```
src/fewshot_eurosat/
    data.py          dataset, fixed test split, K-shot sampler, transforms
    models.py        ResNet18 backbone / classifier
    features.py      one-time embedding extraction and cache
    protonet.py      prototypical classifier
    linear_probe.py  logistic regression on embeddings
    finetune.py      full fine-tuning loop and evaluation
    clip.py          CLIP zero-shot, embeddings, text search
scripts/             experiment entry points (see table above)
tests/               pytest unit tests (no dataset or GPU needed, except one optional test)
results/             CSV results, summary table and figures
docs/                explanation of each part
```

## Limitations and next steps

- RGB only; the 13-band multispectral EuroSAT (with near-infrared) would separate water, roads and
  vegetation much better.
- The ProtoNet encoder is not meta-trained (all 10 classes are test classes), so this is the
  "SimpleShot" variant of Prototypical Networks.
- Fine-tuning hyperparameters were compared with only 3 validation draws per setting.
- Next ideas: remote-sensing pretrained backbones (e.g. SatMAE, RemoteCLIP), feature centring before
  normalisation, and semi-supervised use of the unlabelled pool.

## License

MIT
