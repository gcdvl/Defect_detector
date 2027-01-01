"""Unit tests for defect.robust and scripts.practice_v5."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import defect.robust as robust_mod
from defect.patchcore import PatchCoreExtractor, greedy_coreset, predict_anomaly
from defect.products import learn_product, preprocess_photo
from defect.robust import (
    COPY_SETS,
    TEST_CHANGES,
    Change,
    LearnResult,
    apply_change,
    extract_patches,
    heatmap_from_patches,
    learn_bank,
    load_resized,
    score_patches,
    threshold_from,
    to_input,
)
from scripts.practice_v5 import choose_version


def _make_photos(directory: Path, count: int, size: tuple[int, int] = (64, 64)) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    paths: list[Path] = []
    for i in range(count):
        arr = rng.integers(80, 180, size=(size[0], size[1], 3), dtype=np.uint8)
        p = directory / f"img_{i:02d}.png"
        Image.fromarray(arr).save(p)
        paths.append(p)
    return paths


def test_to_input_load_resized_matches_preprocess_photo(tmp_path: Path) -> None:
    # 1. Square photo
    sq_path = _make_photos(tmp_path / "sq", 1, size=(64, 64))[0]
    assert torch.equal(to_input(load_resized(sq_path)), preprocess_photo(sq_path))

    # 2. Non-square photo
    rect_path = _make_photos(tmp_path / "rect", 1, size=(48, 80))[0]
    assert torch.equal(to_input(load_resized(rect_path)), preprocess_photo(rect_path))

    # 3. Photo with EXIF orientation
    upright = np.zeros((64, 64, 3), dtype=np.uint8)
    upright[:32, :, 0] = 255
    upright[32:, :, 2] = 255
    stored = Image.fromarray(upright).rotate(90, expand=True)
    exif = Image.Exif()
    exif[274] = 6
    exif_path = tmp_path / "exif.jpg"
    stored.save(exif_path, exif=exif, quality=100, subsampling=0)
    assert torch.equal(to_input(load_resized(exif_path)), preprocess_photo(exif_path))


def test_score_patches_equals_predict_anomaly() -> None:
    torch.manual_seed(0)
    extractor = PatchCoreExtractor(pretrained=False)
    img_tensor = torch.rand(3, 224, 224)
    bank = torch.randn(15, 384)

    patches = extract_patches(extractor, img_tensor)
    assert patches.shape == (784, 384)
    _, expected_score = predict_anomaly(extractor, bank, img_tensor, sigma=4.0, image_size=224)
    hm = heatmap_from_patches(patches, bank)
    actual_score = score_patches(patches, bank)
    assert actual_score == pytest.approx(float(np.max(hm)), abs=1e-7)
    assert actual_score == pytest.approx(expected_score, abs=1e-6)


def test_learn_bank_matches_learn_product_no_copies(tmp_path: Path) -> None:
    photos = _make_photos(tmp_path / "photos", 20)
    extractor = PatchCoreExtractor(pretrained=False)

    meta = learn_product("part_v5_eq", photos, products_root=tmp_path / "prods", extractor=extractor)
    saved_bank = torch.load(
        tmp_path / "prods" / "part_v5_eq" / "memory_bank.pt",
        map_location="cpu",
        weights_only=True,
    )["memory_bank"]

    images256 = [load_resized(p) for p in photos]
    res = learn_bank(images256, extractor, bank_copies=(), score_copies=None)

    assert torch.equal(res.bank, saved_bank)
    assert threshold_from(res, None) == pytest.approx(float(meta["threshold"]), abs=1e-7)


def test_no_fold_leak_and_fixed_bank_size(monkeypatch: pytest.MonkeyPatch) -> None:
    n = 10
    # Encode photo index i in G/R ratio (invariant to brightness and rotation) and R=100
    images256 = []
    for i in range(n):
        arr = np.zeros((256, 256, 3), dtype=np.uint8)
        arr[:, :, 0] = 100
        arr[:, :, 1] = 10 + i * 20
        images256.append(Image.fromarray(arr))

    class DummyExtractor(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Channel 0 encodes photo_id (G/R * 100), Channel 1 encodes R*255 (tracks brightness copies)
            r_mean = float(x[0, 0].mean())
            g_mean = float(x[0, 1].mean())
            photo_tag = (g_mean / r_mean) * 100.0
            out = torch.zeros((1, 384, 28, 28), dtype=torch.float32)
            out[:, 0, :, :] = photo_tag
            out[:, 1, :, :] = r_mean * 255.0
            return out

    extractor = DummyExtractor()
    recorded_calls: list[tuple[torch.Tensor, float]] = []

    def spy_coreset(features: torch.Tensor, ratio: float = 0.1, seed: int = 42) -> torch.Tensor:
        recorded_calls.append((features.clone(), ratio))
        return greedy_coreset(features, ratio=ratio, seed=seed)

    monkeypatch.setattr(robust_mod, "greedy_coreset", spy_coreset)

    copies = COPY_SETS["mild"]
    res = learn_bank(images256, extractor, bank_copies=copies, score_copies={"mild": copies})  # type: ignore[arg-type]

    # 5 fold calls + 1 final call = 6 calls
    assert len(recorded_calls) == 6
    folds = robust_mod.make_folds(n)

    for fold_idx, val_indices in enumerate(folds):
        feats, ratio = recorded_calls[fold_idx]
        assert ratio == pytest.approx(0.1 / (1 + len(copies)))
        assert feats.shape[0] == (n - len(val_indices)) * (1 + len(copies)) * 784

        unique_tags = torch.unique(feats[:, 0]).tolist()
        for vi in val_indices:
            held_out_tag = float(10 + vi * 20)
            assert all(abs(u - held_out_tag) > 1.0 for u in unique_tags)
        for ti in range(n):
            if ti not in val_indices:
                train_tag = float(10 + ti * 20)
                mask = torch.abs(feats[:, 0] - train_tag) < 1.0
                # All 5 variants (1 original + 4 copies) * 784 patches must be present
                assert int(mask.sum().item()) == (1 + len(copies)) * 784

    # Bank rows with 4 copies == bank rows with no copies
    res_no_copies = learn_bank(images256, extractor, bank_copies=(), score_copies=None)  # type: ignore[arg-type]
    assert res.bank.shape[0] == res_no_copies.bank.shape[0]


def test_rotation_crop_and_angle_limit() -> None:
    white = Image.fromarray(np.full((256, 256, 3), 255, dtype=np.uint8))
    for angle in (3.0, 5.0, 7.0, 8.5):
        t = to_input(apply_change(white, Change(f"r{angle}", rotate=angle)))
        assert float(t.min()) > 0.99

    with pytest.raises(ValueError, match="8.5"):
        apply_change(white, Change("too_big", rotate=10.0))


def test_brightness_and_none_change() -> None:
    rng = np.random.default_rng(11)
    img = Image.fromarray(rng.integers(80, 160, size=(256, 256, 3), dtype=np.uint8))

    unchanged = apply_change(img, Change("none"))
    assert np.array_equal(np.asarray(unchanged), np.asarray(img))

    darker = apply_change(img, Change("darker", brightness=0.75))
    brighter = apply_change(img, Change("brighter", brightness=1.25))
    assert float(np.asarray(darker).mean()) < float(np.asarray(img).mean())
    assert float(np.asarray(brighter).mean()) > float(np.asarray(img).mean())


def test_copy_sets_disjoint_from_test_changes_and_no_blur() -> None:
    copy_rotations = {ch.rotate for s in COPY_SETS.values() for ch in s if ch.rotate != 0.0}
    copy_brightness = {ch.brightness for s in COPY_SETS.values() for ch in s if ch.brightness != 1.0}
    assert all(ch.blur == 0.0 for s in COPY_SETS.values() for ch in s)

    for tc in TEST_CHANGES:
        if tc.name == "none":
            continue
        if tc.rotate != 0.0:
            assert tc.rotate not in copy_rotations
        if tc.brightness != 1.0:
            assert tc.brightness not in copy_brightness


def test_threshold_from_pools_copy_scores() -> None:
    res = LearnResult(
        bank=torch.empty(0),
        original_scores=[1.0, 2.0, 3.0, 4.0, 5.0],
        copy_scores={"mild": [10.0, 20.0, 30.0, 40.0, 50.0]},
        bank_seconds=0.0,
        scoring_seconds=0.0,
    )
    assert threshold_from(res, None) == pytest.approx(float(np.percentile([1, 2, 3, 4, 5], 95)))
    assert threshold_from(res, "mild") == pytest.approx(
        float(np.percentile([1, 2, 3, 4, 5, 10, 20, 30, 40, 50], 95))
    )


def test_choose_version_cases() -> None:
    # 1. Clear winner (C_mild)
    rows1 = [
        {"version": "A", "unchanged_auroc": 0.95, "unchanged_recall": 0.90, "changed_far_mean": 0.40},
        {"version": "D_mild", "unchanged_auroc": 0.95, "unchanged_recall": 0.88, "changed_far_mean": 0.25},
        {"version": "C_mild", "unchanged_auroc": 0.95, "unchanged_recall": 0.87, "changed_far_mean": 0.10},
    ]
    assert choose_version(rows1) == "C_mild"

    # 2. Ineligible version has lowest FAR (B_wide drops recall > 0.05), so D_mild wins
    rows2 = [
        {"version": "A", "unchanged_auroc": 0.95, "unchanged_recall": 0.90, "changed_far_mean": 0.40},
        {"version": "D_mild", "unchanged_auroc": 0.95, "unchanged_recall": 0.86, "changed_far_mean": 0.20},
        {"version": "B_wide", "unchanged_auroc": 0.95, "unchanged_recall": 0.80, "changed_far_mean": 0.05},
    ]
    assert choose_version(rows2) == "D_mild"

    # 3. Tie within 0.02 picks simpler version in order (D_mild before C_wide)
    rows3 = [
        {"version": "A", "unchanged_auroc": 0.95, "unchanged_recall": 0.90, "changed_far_mean": 0.40},
        {"version": "D_mild", "unchanged_auroc": 0.95, "unchanged_recall": 0.88, "changed_far_mean": 0.115},
        {"version": "C_wide", "unchanged_auroc": 0.95, "unchanged_recall": 0.88, "changed_far_mean": 0.100},
    ]
    assert choose_version(rows3) == "D_mild"

    # 4. A wins when nothing improves FAR by > 0.02
    rows4 = [
        {"version": "A", "unchanged_auroc": 0.95, "unchanged_recall": 0.90, "changed_far_mean": 0.20},
        {"version": "D_mild", "unchanged_auroc": 0.95, "unchanged_recall": 0.89, "changed_far_mean": 0.19},
    ]
    assert choose_version(rows4) == "A"


def test_learning_picks_nested_and_disjoint_from_extras() -> None:
    all_paths = [Path(f"{i:03d}.png") for i in range(100)]
    extras = random.Random(0).sample(all_paths, 60)
    extra_set = set(extras)
    pool = [p for p in all_paths if p not in extra_set]

    picked = random.Random(42).sample(pool, 20)
    size10 = picked[:10]
    size20 = picked[:20]

    assert size20[:10] == size10
    assert set(size20).isdisjoint(extra_set)
