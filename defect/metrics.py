"""Evaluation metrics for MVTec AD anomaly detection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _to_float_array(values, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if np.isnan(arr).any():
        raise ValueError(f"{name} must not contain NaN.")
    return arr


def _validate_binary_pair(
    labels,
    scores,
    *,
    flatten: bool = False,
    require_two_classes: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(labels)
    y_score = _to_float_array(scores, "scores")

    if y_true.size == 0:
        raise ValueError("labels must not be empty.")
    if np.isnan(y_true.astype(np.float64)).any():
        raise ValueError("labels must not contain NaN.")

    if flatten:
        if y_true.shape != y_score.shape:
            raise ValueError(
                f"Shape mismatch: masks shape {y_true.shape} != heatmaps shape {y_score.shape}."
            )
        y_true = y_true.ravel()
        y_score = y_score.ravel()
    else:
        if y_true.ndim != 1 or y_score.ndim != 1:
            raise ValueError("labels and scores must be 1D.")
        if y_true.shape[0] != y_score.shape[0]:
            raise ValueError(
                f"Length mismatch: labels ({y_true.shape[0]}) != scores ({y_score.shape[0]})."
            )

    unique_labels = np.unique(y_true)
    if not np.all(np.isin(unique_labels, [0, 1])):
        raise ValueError(f"labels must contain only 0 and 1, got {unique_labels.tolist()}.")
    if require_two_classes and len(unique_labels) < 2:
        raise ValueError("labels must contain both classes (0 and 1).")

    return y_true.astype(np.int64), y_score


def image_auroc(labels, scores) -> float:
    """Compute image-level AUROC (1=defect, higher score=more anomalous)."""
    y_true, y_score = _validate_binary_pair(labels, scores, flatten=False, require_two_classes=True)
    return float(roc_auc_score(y_true, y_score))


def pixel_auroc(masks, heatmaps) -> float:
    """Compute pixel-level AUROC pooled over all pixels."""
    y_true, y_score = _validate_binary_pair(masks, heatmaps, flatten=True, require_two_classes=True)
    return float(roc_auc_score(y_true, y_score))


def pixel_ap(masks, heatmaps) -> float:
    """Compute pixel-level average precision pooled over all pixels."""
    y_true, y_score = _validate_binary_pair(masks, heatmaps, flatten=True, require_two_classes=True)
    return float(average_precision_score(y_true, y_score))


def far_at_recall(labels, scores, target: float = 0.95) -> dict[str, float | int]:
    """Compute false-alarm rate at the highest threshold with recall >= target (score >= threshold)."""
    if not 0.0 < target <= 1.0:
        raise ValueError(f"target recall must be in (0.0, 1.0], got {target}.")

    y_true, y_score = _validate_binary_pair(labels, scores, flatten=False, require_two_classes=True)
    is_defect = y_true == 1
    is_good = ~is_defect
    n_defect = int(is_defect.sum())
    n_good = int(is_good.sum())

    # Evaluate unique scores from highest to lowest; first threshold meeting target is the highest.
    for threshold in np.unique(y_score)[::-1]:
        pred_defect = y_score >= threshold
        tp = int((pred_defect & is_defect).sum())
        recall = tp / n_defect
        if recall >= target:
            fp = int((pred_defect & is_good).sum())
            return {
                "false_alarm_rate": float(fp / n_good),
                "actual_recall": float(recall),
                "threshold": float(threshold),
                "n_good": n_good,
                "n_defect": n_defect,
            }

    raise RuntimeError("Failed to find a threshold achieving target recall.")


def deployable_threshold(val_scores) -> float:
    """Return the 95th percentile of validation image scores."""
    scores = _to_float_array(val_scores, "val_scores")
    if scores.ndim != 1:
        raise ValueError("val_scores must be 1D.")
    return float(np.percentile(scores, 95))


def evaluate_threshold(labels, scores, threshold: float) -> dict[str, float | int]:
    """Evaluate predictions where score > threshold is classified as defect."""
    if np.isnan(threshold):
        raise ValueError("threshold must not be NaN.")

    y_true, y_score = _validate_binary_pair(labels, scores, flatten=False, require_two_classes=True)
    is_defect = y_true == 1
    is_good = ~is_defect
    n_defect = int(is_defect.sum())
    n_good = int(is_good.sum())

    pred_defect = y_score > float(threshold)
    tp = int((pred_defect & is_defect).sum())
    fp = int((pred_defect & is_good).sum())
    tn = n_good - fp
    fn = n_defect - tp

    return {
        "recall": float(tp / n_defect),
        "false_alarm_rate": float(fp / n_good),
        "threshold": float(threshold),
        "n_good": n_good,
        "n_defect": n_defect,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }
