"""Unit tests for defect.metrics with hand-calculated expected values."""

from __future__ import annotations

import numpy as np
import pytest

from defect.metrics import (
    deployable_threshold,
    evaluate_threshold,
    far_at_recall,
    image_auroc,
    pixel_ap,
    pixel_auroc,
)


def test_perfect_scores() -> None:
    labels = [0, 0, 1, 1]
    scores = [0.1, 0.2, 0.8, 0.9]

    assert image_auroc(labels, scores) == pytest.approx(1.0)

    far = far_at_recall(labels, scores, target=0.95)
    assert far["false_alarm_rate"] == pytest.approx(0.0)
    assert far["actual_recall"] == pytest.approx(1.0)
    assert far["threshold"] == pytest.approx(0.8)
    assert far["n_good"] == 2
    assert far["n_defect"] == 2

    ev = evaluate_threshold(labels, scores, threshold=0.5)
    assert ev["recall"] == pytest.approx(1.0)
    assert ev["false_alarm_rate"] == pytest.approx(0.0)
    assert ev["n_good"] == 2
    assert ev["n_defect"] == 2
    assert ev["tp"] == 2
    assert ev["fp"] == 0
    assert ev["tn"] == 2
    assert ev["fn"] == 0


def test_reversed_scores() -> None:
    labels = [0, 0, 1, 1]
    scores = [0.8, 0.9, 0.1, 0.2]

    assert image_auroc(labels, scores) == pytest.approx(0.0)

    far = far_at_recall(labels, scores, target=0.95)
    assert far["false_alarm_rate"] == pytest.approx(1.0)
    assert far["actual_recall"] == pytest.approx(1.0)
    assert far["threshold"] == pytest.approx(0.1)

    ev = evaluate_threshold(labels, scores, threshold=0.5)
    assert ev["recall"] == pytest.approx(0.0)
    assert ev["false_alarm_rate"] == pytest.approx(1.0)
    assert ev["tp"] == 0
    assert ev["fp"] == 2


def test_all_tied_scores() -> None:
    labels = [0, 0, 1, 1]
    scores = [0.5, 0.5, 0.5, 0.5]

    assert image_auroc(labels, scores) == pytest.approx(0.5)

    # far_at_recall predicts defect when score >= threshold
    far = far_at_recall(labels, scores, target=0.95)
    assert far["false_alarm_rate"] == pytest.approx(1.0)
    assert far["actual_recall"] == pytest.approx(1.0)
    assert far["threshold"] == pytest.approx(0.5)

    # evaluate_threshold predicts defect when score > threshold (strict)
    ev = evaluate_threshold(labels, scores, threshold=0.5)
    assert ev["recall"] == pytest.approx(0.0)
    assert ev["false_alarm_rate"] == pytest.approx(0.0)
    assert ev["tp"] == 0
    assert ev["fp"] == 0


def test_ties_at_threshold() -> None:
    labels = [0, 0, 1, 1]
    scores = [0.2, 0.5, 0.5, 0.9]

    # At 0.9 recall is 0.5 < 0.95; at 0.5 (with >=) one good and both defects are flagged
    far = far_at_recall(labels, scores, target=0.95)
    assert far["threshold"] == pytest.approx(0.5)
    assert far["actual_recall"] == pytest.approx(1.0)
    assert far["false_alarm_rate"] == pytest.approx(0.5)

    # With strict >, only 0.9 is flagged
    ev = evaluate_threshold(labels, scores, threshold=0.5)
    assert ev["recall"] == pytest.approx(0.5)
    assert ev["false_alarm_rate"] == pytest.approx(0.0)
    assert ev["tp"] == 1
    assert ev["fp"] == 0
    assert ev["tn"] == 2
    assert ev["fn"] == 1


def test_pixel_metrics_pooled() -> None:
    # 2 images of 2x2: all positive pixels strictly above all negative pixels
    masks = np.array(
        [
            [[0, 0], [0, 0]],
            [[0, 0], [1, 1]],
        ]
    )
    heatmaps = np.array(
        [
            [[0.1, 0.2], [0.1, 0.2]],
            [[0.1, 0.2], [0.8, 0.9]],
        ]
    )
    assert pixel_auroc(masks, heatmaps) == pytest.approx(1.0)
    assert pixel_ap(masks, heatmaps) == pytest.approx(1.0)

    # Hand-calculated non-perfect case:
    # sorted descending: 0.9 (1), 0.6 (0), 0.4 (1), 0.1 (0)
    # AUROC = 3 / 4 = 0.75; AP = 1.0 * 0.5 + (2/3) * 0.5 = 5/6
    masks2 = np.array([[[0, 1], [0, 1]]])
    heatmaps2 = np.array([[[0.1, 0.4], [0.6, 0.9]]])
    assert pixel_auroc(masks2, heatmaps2) == pytest.approx(0.75)
    assert pixel_ap(masks2, heatmaps2) == pytest.approx(5.0 / 6.0)


def test_deployable_threshold() -> None:
    val_scores = np.arange(21, dtype=float)  # 0..20 -> 95th percentile is 19.0
    assert deployable_threshold(val_scores) == pytest.approx(19.0)


def test_error_cases() -> None:
    # Empty inputs
    with pytest.raises(ValueError):
        image_auroc([], [])
    with pytest.raises(ValueError):
        pixel_auroc(np.empty((0, 2, 2)), np.empty((0, 2, 2)))
    with pytest.raises(ValueError):
        pixel_ap(np.empty((0, 2, 2)), np.empty((0, 2, 2)))
    with pytest.raises(ValueError):
        far_at_recall([], [])
    with pytest.raises(ValueError):
        deployable_threshold([])
    with pytest.raises(ValueError):
        evaluate_threshold([], [], 0.5)

    # Mismatched lengths / shapes
    with pytest.raises(ValueError):
        image_auroc([0, 1], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        pixel_auroc(np.zeros((1, 2, 2)), np.zeros((1, 2, 3)))
    with pytest.raises(ValueError):
        pixel_ap(np.zeros((1, 2, 2)), np.zeros((2, 2, 2)))
    with pytest.raises(ValueError):
        far_at_recall([0, 1], [0.5])
    with pytest.raises(ValueError):
        evaluate_threshold([0, 1], [0.5], 0.5)

    # NaN values
    with pytest.raises(ValueError):
        image_auroc([0, 1], [0.1, float("nan")])
    with pytest.raises(ValueError):
        pixel_auroc(np.array([[0, 1]]), np.array([[0.1, np.nan]]))
    with pytest.raises(ValueError):
        pixel_ap(np.array([[0, 1]]), np.array([[0.1, np.nan]]))
    with pytest.raises(ValueError):
        far_at_recall([0, 1], [np.nan, 0.5])
    with pytest.raises(ValueError):
        deployable_threshold([0.1, np.nan, 0.3])
    with pytest.raises(ValueError):
        evaluate_threshold([0, 1], [0.1, 0.5], float("nan"))

    # Only one class where two are needed
    with pytest.raises(ValueError):
        image_auroc([0, 0, 0], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        pixel_auroc(np.zeros((2, 2, 2)), np.random.rand(2, 2, 2))
    with pytest.raises(ValueError):
        pixel_ap(np.ones((2, 2, 2)), np.random.rand(2, 2, 2))
    with pytest.raises(ValueError):
        far_at_recall([1, 1], [0.2, 0.8])
    with pytest.raises(ValueError):
        evaluate_threshold([0, 0], [0.2, 0.8], 0.5)
