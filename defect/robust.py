"""Robustness transforms, 5-fold cross-validation bank learning, and threshold selection."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps
from scipy.ndimage import gaussian_filter
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from defect.metrics import deployable_threshold
from defect.patchcore import PatchCoreExtractor, greedy_coreset, nearest_patch_distances

RESIZE_SIZE = 256
CROP_SIZE = 224
PATCH_GRID_SIZE = 28
CORESET_BASE_RATIO = 0.1
MAX_ROTATE_DEG = 8.5
FOLD_SEED = 42
N_FOLDS = 5


@dataclass(frozen=True)
class Change:
    """Single image perturbation specification."""

    name: str
    rotate: float = 0.0
    brightness: float = 1.0
    blur: float = 0.0


COPY_SETS: dict[str, tuple[Change, ...]] = {
    "mild": (
        Change("rot_m3", rotate=-3.0),
        Change("rot_p3", rotate=3.0),
        Change("bri_085", brightness=0.85),
        Change("bri_115", brightness=1.15),
    ),
    "wide": (
        Change("rot_m7", rotate=-7.0),
        Change("rot_p7", rotate=7.0),
        Change("bri_070", brightness=0.70),
        Change("bri_130", brightness=1.30),
    ),
}

TEST_CHANGES: tuple[Change, ...] = (
    Change("none"),
    Change("darker", brightness=0.75),
    Change("brighter", brightness=1.25),
    Change("blur", blur=1.0),
    Change("rotate", rotate=5.0),
)


@dataclass
class LearnResult:
    """Outputs and timing from `learn_bank`."""

    bank: torch.Tensor
    original_scores: list[float]
    copy_scores: dict[str, list[float]]
    bank_seconds: float
    scoring_seconds: float
    heat_min: float = 0.0


def load_resized(path: str | Path) -> Image.Image:
    """Open image, apply EXIF orientation, convert to RGB, and resize to 256x256 bilinear."""
    with Image.open(path) as img:
        rgb = ImageOps.exif_transpose(img).convert("RGB")
        return TF.resize(rgb, [RESIZE_SIZE, RESIZE_SIZE], interpolation=InterpolationMode.BILINEAR)


def apply_change(img256: Image.Image, change: Change) -> Image.Image:
    """Apply rotation, brightness, and blur perturbations to a 256x256 PIL image."""
    if abs(change.rotate) > MAX_ROTATE_DEG:
        raise ValueError(
            f"abs(rotate) must be <= {MAX_ROTATE_DEG} to avoid empty crop corners, got {change.rotate}."
        )
    out = img256
    if change.rotate != 0.0:
        out = TF.rotate(out, angle=change.rotate, interpolation=InterpolationMode.BILINEAR, fill=0)
    if change.brightness != 1.0:
        out = TF.adjust_brightness(out, change.brightness)
    if change.blur != 0.0:
        out = out.filter(ImageFilter.GaussianBlur(radius=change.blur))
    return out


def to_input(img256: Image.Image) -> torch.Tensor:
    """Center crop 256x256 image to 224x224 and convert to float tensor in [0, 1]."""
    cropped = TF.center_crop(img256, [CROP_SIZE, CROP_SIZE])
    return TF.to_tensor(cropped)


@torch.no_grad()
def extract_patches(extractor: PatchCoreExtractor, tensor: torch.Tensor) -> torch.Tensor:
    """Extract (784, 384) CPU patch embeddings for a single (3, 224, 224) tensor."""
    extractor.eval()
    device = next(extractor.parameters()).device
    feat_map = extractor(tensor.unsqueeze(0).to(device))
    _, c, h_p, w_p = feat_map.shape
    return feat_map.squeeze(0).permute(1, 2, 0).reshape(h_p * w_p, c).cpu()


def heatmap_from_patches(patches: torch.Tensor, bank: torch.Tensor) -> np.ndarray:
    """Compute smoothed (224, 224) anomaly heatmap from (784, 384) patches and memory bank."""
    min_dists = nearest_patch_distances(patches, bank)
    dist_map = min_dists.view(1, 1, PATCH_GRID_SIZE, PATCH_GRID_SIZE)
    upsampled = (
        F.interpolate(dist_map, size=(CROP_SIZE, CROP_SIZE), mode="bilinear", align_corners=False)
        .squeeze()
        .cpu()
        .numpy()
    )
    return gaussian_filter(upsampled, sigma=4.0).astype(np.float32)


def score_patches(patches: torch.Tensor, bank: torch.Tensor) -> float:
    """Compute image anomaly score from (784, 384) patches and memory bank."""
    return float(np.max(heatmap_from_patches(patches, bank)))


def make_folds(n: int) -> list[list[int]]:
    """Create 5 cross-validation folds identical to `learn_product` (seed 42)."""
    if n < N_FOLDS:
        raise ValueError(f"Need at least {N_FOLDS} photos for {N_FOLDS}-fold CV, got {n}.")
    indices = list(range(n))
    random.Random(FOLD_SEED).shuffle(indices)
    return [indices[i::N_FOLDS] for i in range(N_FOLDS)]


def _change_key(idx: int, change: Change) -> tuple[int, float, float, float]:
    return (idx, change.rotate, change.brightness, change.blur)


def learn_bank(
    images256: Sequence[Image.Image],
    extractor: PatchCoreExtractor,
    bank_copies: tuple[Change, ...] = (),
    score_copies: dict[str, tuple[Change, ...]] | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> LearnResult:
    """Learn a PatchCore memory bank with optional training copies and 5-fold CV scoring."""
    n = len(images256)
    folds = make_folds(n)
    score_copies = score_copies or {}

    bank_seconds = 0.0
    scoring_seconds = 0.0

    # 1. Extract originals (counted in bank_seconds)
    t0 = time.perf_counter()
    orig_patches = [extract_patches(extractor, to_input(img)) for img in images256]
    bank_seconds += time.perf_counter() - t0

    # 2. Extract bank_copies once (counted in bank_seconds)
    patch_cache: dict[tuple[int, float, float, float], torch.Tensor] = {}
    t0 = time.perf_counter()
    for ch in bank_copies:
        for i, img in enumerate(images256):
            key = _change_key(i, ch)
            if key not in patch_cache:
                patch_cache[key] = extract_patches(extractor, to_input(apply_change(img, ch)))
    bank_seconds += time.perf_counter() - t0

    # 3. Extract any remaining score_copies once (counted in scoring_seconds)
    t0 = time.perf_counter()
    for changes in score_copies.values():
        for ch in changes:
            for i, img in enumerate(images256):
                key = _change_key(i, ch)
                if key not in patch_cache:
                    patch_cache[key] = extract_patches(extractor, to_input(apply_change(img, ch)))
    scoring_seconds += time.perf_counter() - t0

    if progress_cb is not None:
        progress_cb(0.35, "Extracted features...")

    coreset_ratio = CORESET_BASE_RATIO / (1 + len(bank_copies))
    original_scores: list[float] = []
    copy_scores: dict[str, list[float]] = {name: [] for name in score_copies}
    orig_heat_mins: list[float] = []

    # 4. 5-fold CV: keep held-out photos and all their copies out of the fold bank
    for f_idx, val_indices in enumerate(folds):
        val_set = set(val_indices)
        train_idx = [i for i in range(n) if i not in val_set]

        t0 = time.perf_counter()
        parts = [orig_patches[i] for i in train_idx]
        for ch in bank_copies:
            parts.extend(patch_cache[_change_key(i, ch)] for i in train_idx)
        fold_patches = torch.cat(parts, dim=0)
        fold_bank = greedy_coreset(fold_patches, ratio=coreset_ratio, seed=FOLD_SEED)
        bank_seconds += time.perf_counter() - t0

        t0 = time.perf_counter()
        for vi in val_indices:
            orig_hm = heatmap_from_patches(orig_patches[vi], fold_bank)
            original_scores.append(float(np.max(orig_hm)))
            orig_heat_mins.append(float(np.min(orig_hm)))
            for set_name, changes in score_copies.items():
                for ch in changes:
                    copy_scores[set_name].append(
                        score_patches(patch_cache[_change_key(vi, ch)], fold_bank)
                    )
        scoring_seconds += time.perf_counter() - t0

        if progress_cb is not None:
            progress_cb(0.35 + 0.50 * ((f_idx + 1) / N_FOLDS), f"Cross-validation fold {f_idx + 1}/{N_FOLDS}...")

    # 5. Final bank from all photos + bank_copies
    t0 = time.perf_counter()
    all_parts = list(orig_patches)
    for ch in bank_copies:
        all_parts.extend(patch_cache[_change_key(i, ch)] for i in range(n))
    all_patches = torch.cat(all_parts, dim=0)
    final_bank = greedy_coreset(all_patches, ratio=coreset_ratio, seed=FOLD_SEED)
    bank_seconds += time.perf_counter() - t0

    if progress_cb is not None:
        progress_cb(0.98, "Built final memory bank.")

    return LearnResult(
        bank=final_bank,
        original_scores=original_scores,
        copy_scores=copy_scores,
        bank_seconds=bank_seconds,
        scoring_seconds=scoring_seconds,
        heat_min=float(min(orig_heat_mins)),
    )


def threshold_from(result: LearnResult, copy_set: str | None = None) -> float:
    """Compute deployable 95th-percentile threshold from original scores (and optional copy set)."""
    if copy_set is None:
        return deployable_threshold(result.original_scores)
    return deployable_threshold(list(result.original_scores) + list(result.copy_scores[copy_set]))
