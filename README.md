# Few-shot land-use classification on EuroSAT

How well can we classify satellite images when we only have **1, 5 or 10 labelled examples per class**?
This project compares two approaches on the [EuroSAT](https://github.com/phelber/EuroSAT) RGB dataset
(27,000 Sentinel-2 image patches, 64x64 px, 10 land-use classes):

1. **Fine-tuning** an ImageNet-pretrained ResNet18 on the few labelled images.
2. **Prototypical Networks**: embed every image with the pretrained backbone, average the
   embeddings of each class into a *prototype*, and label a new image by its nearest prototype.

Each setting (K = 1, 5, 10 shots) is repeated over several random draws of the labelled images,
and results are reported as mean ± standard deviation.
An optional add-on uses **CLIP** for zero-shot classification and text-to-image search
("show me rivers next to farmland").

> Status: work in progress. Results, figures and the write-up will be added here.

## Project layout

```
src/fewshot_eurosat/   library code (data, models, methods, evaluation)
scripts/               entry points that run experiments and make figures
tests/                 pytest unit tests
results/               metrics (CSV) and figures produced by the scripts
docs/                  short explanations of each part of the project
data/                  EuroSAT is downloaded here (not committed)
```

## Setup

```bash
python -m venv .venv
# activate it, then install PyTorch for your CUDA version (https://pytorch.org/get-started/locally/)
pip install -r requirements.txt
pip install -e .
```

The dataset is downloaded by `torchvision.datasets.EuroSAT(root="data", download=True)`.

## License

MIT
