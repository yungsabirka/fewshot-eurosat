"""CLIP: one embedding space for images and text.

CLIP (Radford et al., 2021) was trained on 400 million (image, caption) pairs
to put an image and its caption close together. So we can:
- classify with no labelled images at all ("zero-shot"), by comparing an image
  with the text "a satellite photo of a river", "... of a forest", and so on;
- search images with free text ("a river crossing farmland");
- use its image embeddings as another backbone for ProtoNet.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torchvision import transforms

from fewshot_eurosat.data import CLASSES, EuroSATSubset, load_eurosat
from fewshot_eurosat.features import CACHE_DIR, FeatureBank, extract_features
from fewshot_eurosat.models import get_device

# The weights are already in the local Hugging Face cache; never go online.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from transformers import CLIPModel, CLIPTokenizer  # noqa: E402  (must follow the env var)

CLIP_NAME = "openai/clip-vit-base-patch32"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# Folder names like "SeaLake" are not good English; CLIP understands phrases.
CLASS_PHRASES = {
    "AnnualCrop": "annual crop land",
    "Forest": "a forest",
    "HerbaceousVegetation": "herbaceous vegetation land",
    "Highway": "a highway or road",
    "Industrial": "industrial buildings",
    "Pasture": "pasture land",
    "PermanentCrop": "permanent crop land",
    "Residential": "residential buildings",
    "River": "a river",
    "SeaLake": "a sea or lake",
}
# Averaging several phrasings ("prompt ensembling") makes zero-shot more robust.
PROMPT_TEMPLATES = (
    "a satellite photo of {}.",
    "an aerial photo of {}.",
    "a centered satellite photo of {}.",
    "a low resolution satellite image of {}.",
)


class ClipImageEncoder(torch.nn.Module):
    """Wraps CLIP's vision tower so it maps (B, 3, 224, 224) to (B, 512) embeddings."""

    def __init__(self, model: CLIPModel) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model.get_image_features(pixel_values=pixel_values).pooler_output


def load_clip(device: torch.device | None = None) -> tuple[CLIPModel, CLIPTokenizer]:
    device = device or get_device()
    model = CLIPModel.from_pretrained(CLIP_NAME).to(device).eval()
    return model, CLIPTokenizer.from_pretrained(CLIP_NAME)


def clip_transform() -> transforms.Compose:
    """Same preprocessing as CLIP's own image processor for square images."""
    return transforms.Compose(
        [
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(CLIP_MEAN, CLIP_STD),
        ]
    )


@torch.no_grad()
def encode_text(model: CLIPModel, tokenizer: CLIPTokenizer, texts: Sequence[str]) -> torch.Tensor:
    """L2-normalised text embeddings, (len(texts), 512), on the CPU."""
    device = next(model.parameters()).device
    tokens = tokenizer(list(texts), padding=True, return_tensors="pt").to(device)
    features = model.get_text_features(**tokens).pooler_output
    return F.normalize(features.float(), dim=1).cpu()


def class_text_embeddings(model: CLIPModel, tokenizer: CLIPTokenizer) -> torch.Tensor:
    """One embedding per class: the mean over prompt templates, re-normalised. (10, 512)."""
    per_class = []
    for name in CLASSES:
        prompts = [template.format(CLASS_PHRASES[name]) for template in PROMPT_TEMPLATES]
        per_class.append(encode_text(model, tokenizer, prompts).mean(dim=0))
    return F.normalize(torch.stack(per_class), dim=1)


def load_or_compute_clip_features(num_workers: int = 4, recompute: bool = False) -> FeatureBank:
    """CLIP image embeddings of all 27,000 images, computed once and cached."""
    path = CACHE_DIR / "clip_vitb32_224px.pt"
    if path.exists() and not recompute:
        saved = torch.load(path)
        return FeatureBank(saved["features"], saved["labels"], saved["backbone"])

    model, _ = load_clip()
    dataset = load_eurosat()
    full = EuroSATSubset(dataset, range(len(dataset)), clip_transform())
    features, labels = extract_features(ClipImageEncoder(model), full, num_workers=num_workers)

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"features": features, "labels": labels, "backbone": "clip-vit-b32"}, path)
    return FeatureBank(features, labels, "clip-vit-b32")


def zero_shot_predict(image_features: torch.Tensor, text_features: torch.Tensor) -> torch.Tensor:
    """Label = the class whose text embedding is most similar (cosine) to the image."""
    return (F.normalize(image_features, dim=1) @ text_features.T).argmax(dim=1)


def search(
    image_features: torch.Tensor, query_feature: torch.Tensor, top_k: int = 8
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (scores, row indices) of the top_k images most similar to one text query."""
    scores = F.normalize(image_features, dim=1) @ query_feature
    return scores.topk(top_k)
