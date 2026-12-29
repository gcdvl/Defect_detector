"""Unit tests for defect.patchcore without downloading pretrained weights."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from defect.patchcore import (
    PatchCoreExtractor,
    compute_heatmap,
    greedy_coreset,
    nearest_patch_distances,
    predict_anomaly,
    score_image,
)
from scripts.compare_v2 import paired_bootstrap_auroc_diff
from scripts.evaluate_patchcore import evaluate as evaluate_patchcore
from scripts.evaluate_patchcore import load_memory_bank
from scripts.train_patchcore import train as train_patchcore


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


def test_336_image_gives_42x42_patch_grid_and_224_heatmap() -> None:
    torch.manual_seed(3)
    extractor = PatchCoreExtractor(pretrained=False)
    img = torch.rand(3, 336, 336)

    feat_map = extractor(img.unsqueeze(0))
    assert feat_map.shape == (1, 384, 42, 42)

    patches = feat_map.squeeze(0).permute(1, 2, 0).reshape(-1, 384)
    bank = greedy_coreset(patches, ratio=0.1, seed=42)
    heatmap = compute_heatmap(extractor, bank, img, sigma=4.0, image_size=224)
    assert heatmap.shape == (224, 224)


def test_load_memory_bank_size_mismatch_and_v1_compat(tmp_path: Path) -> None:
    bank_tensor = torch.randn(10, 384)

    v2_path = tmp_path / "v2_bank.pt"
    torch.save({"memory_bank": bank_tensor, "resize": 384, "crop": 336}, v2_path)
    loaded = load_memory_bank(v2_path, resize=384, crop=336, device=torch.device("cpu"))
    assert torch.equal(loaded, bank_tensor)

    with pytest.raises(ValueError, match="Size mismatch"):
        load_memory_bank(v2_path, resize=256, crop=224, device=torch.device("cpu"))

    v1_path = tmp_path / "v1_bank.pt"
    torch.save(bank_tensor, v1_path)
    loaded_v1 = load_memory_bank(v1_path, resize=256, crop=224, device=torch.device("cpu"))
    assert torch.equal(loaded_v1, bank_tensor)

    with pytest.raises(ValueError, match="Size mismatch"):
        load_memory_bank(v1_path, resize=384, crop=336, device=torch.device("cpu"))


def test_paired_bootstrap_repeatable() -> None:
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s224 = np.array([0.1, 0.2, 0.3, 0.4, 0.35, 0.6, 0.7, 0.8])
    s336 = np.array([0.1, 0.15, 0.2, 0.3, 0.5, 0.65, 0.8, 0.9])

    res1 = paired_bootstrap_auroc_diff(labels, s224, s336, n_resamples=200, seed=42)
    res2 = paired_bootstrap_auroc_diff(labels, s224, s336, n_resamples=200, seed=42)
    assert res1 == res2
    assert res1[1] <= res1[0] <= res1[2]


def test_refuses_non_v1_size_in_v1_output_dir() -> None:
    with pytest.raises(ValueError, match="outputs/patchcore"):
        train_patchcore("bottle", Path("outputs/patchcore"), resize=384, crop=336)

    with pytest.raises(ValueError, match="outputs/patchcore"):
        evaluate_patchcore("bottle", Path("outputs/patchcore"), resize=384, crop=336)
