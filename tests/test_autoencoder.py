"""Unit tests for defect.autoencoder on small synthetic tensors."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from defect.autoencoder import (
    ConvAutoencoder,
    compute_heatmap,
    predict_anomaly,
    score_image,
    seed_everything,
)


def test_output_shape_and_range() -> None:
    seed_everything(42)
    model = ConvAutoencoder()
    x = torch.rand(2, 3, 224, 224)
    out = model(x)

    assert out.shape == (2, 3, 224, 224)
    assert out.min().item() >= 0.0
    assert out.max().item() <= 1.0


def test_heatmap_shape_and_score() -> None:
    seed_everything(42)
    model = ConvAutoencoder()
    img = torch.rand(3, 224, 224)

    heatmap = compute_heatmap(model, img, sigma=4.0)
    assert isinstance(heatmap, np.ndarray)
    assert heatmap.shape == (224, 224)
    assert float(heatmap.min()) >= 0.0

    score = score_image(heatmap)
    assert score == float(np.max(heatmap))

    heatmap2, score2 = predict_anomaly(model, img, sigma=4.0)
    assert np.allclose(heatmap, heatmap2)
    assert score == score2


def test_same_seed_gives_same_result() -> None:
    def _run_once() -> tuple[np.ndarray, float]:
        seed_everything(42)
        model = ConvAutoencoder()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.MSELoss()

        x = torch.rand(4, 3, 224, 224)
        optimizer.zero_grad()
        loss = criterion(model(x), x)
        loss.backward()
        optimizer.step()

        test_img = torch.rand(3, 224, 224)
        return predict_anomaly(model, test_img, sigma=4.0)

    h1, s1 = _run_once()
    h2, s2 = _run_once()

    assert np.array_equal(h1, h2)
    assert s1 == s2
