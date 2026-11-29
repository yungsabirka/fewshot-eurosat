"""Tests for the CLIP helpers that do not need the model weights."""

import torch
import torch.nn.functional as F

from fewshot_eurosat.clip import CLASS_PHRASES, PROMPT_TEMPLATES, search, zero_shot_predict
from fewshot_eurosat.data import CLASSES


def test_every_class_has_a_phrase():
    assert set(CLASS_PHRASES) == set(CLASSES)
    assert all("{}" in template for template in PROMPT_TEMPLATES)


def test_zero_shot_picks_most_similar_text():
    text = F.normalize(torch.eye(3), dim=1)  # three "class" directions
    images = torch.tensor([[0.1, 5.0, 0.0], [2.0, 0.1, 0.1], [0.0, 0.2, 0.9]])
    torch.testing.assert_close(zero_shot_predict(images, text), torch.tensor([1, 0, 2]))


def test_search_returns_best_matches_first():
    images = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.7, 0.7], [0.9, 0.1]])
    scores, rows = search(images, torch.tensor([1.0, 0.0]), top_k=2)
    torch.testing.assert_close(rows, torch.tensor([0, 3]))
    assert scores[0] >= scores[1]
