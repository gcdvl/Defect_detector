"""Unit tests for defect.patchcore without downloading pretrained weights."""

from __future__ import annotations

import numpy as np
import torch

from defect.patchcore import (
    PatchCoreExtractor,
    compute_heatmap,
    greedy_coreset,
    nearest_patch_distances,
    predict_anomaly,
    score_image,
)


def test_coreset_size_and_repeatability() -> None:
    torch.manual_seed(0)
    features = torch.randn(100, 32)

    c1 = greedy_coreset(features, ratio=0.1, seed=42)
    c2 = greedy_coreset(features, ratio=0.1, seed=42)

    assert c1.shape == (10, 32)
    assert torch.equal(c1, c2)


def test_zero_distance_for_stored_patch() -> None:
    torch.manual_seed(1)
    features = torch.randn(50, 16)
    bank = greedy_coreset(features, ratio=0.2, seed=42)

    dists_to_bank = nearest_patch_distances(bank, bank)
    assert torch.allclose(dists_to_bank, torch.zeros(bank.shape[0]), atol=1e-6)


def test_extractor_and_heatmap_shape() -> None:
    torch.manual_seed(2)
    extractor = PatchCoreExtractor(pretrained=False)
    assert not extractor.training
    assert all(not p.requires_grad for p in extractor.parameters())

    img = torch.rand(3, 224, 224)
    feat_map = extractor(img.unsqueeze(0))
    assert feat_map.shape == (1, 384, 28, 28)

    patches = feat_map.squeeze(0).permute(1, 2, 0).reshape(-1, 384)
    bank = greedy_coreset(patches, ratio=0.1, seed=42)

    heatmap = compute_heatmap(extractor, bank, img, sigma=4.0)
    assert isinstance(heatmap, np.ndarray)
    assert heatmap.shape == (224, 224)
    assert float(heatmap.min()) >= 0.0

    heatmap2, score = predict_anomaly(extractor, bank, img, sigma=4.0)
    assert np.allclose(heatmap, heatmap2)
    assert score == score_image(heatmap2) == float(np.max(heatmap2))
