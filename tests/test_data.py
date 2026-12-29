"""Unit tests for defect.data using synthetic images in a temporary directory."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from defect.data import (
    MVTecDataset,
    build_datasets,
    list_test_samples,
    list_train_samples,
    split_train_val,
)


def _save_rgb(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path)


def _save_mask(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path)


def _make_fake_mvtec(root: Path, category: str = "widget", n_train: int = 10) -> Path:
    cat_dir = root / category

    # Create train/good images
    for i in range(n_train):
        img = np.full((64, 64, 3), fill_value=(i * 20) % 256, dtype=np.uint8)
        _save_rgb(cat_dir / "train" / "good" / f"{i:03d}.png", img)

    # Create test/good images (no masks)
    for i in range(2):
        img = np.full((64, 64, 3), fill_value=255, dtype=np.uint8)
        _save_rgb(cat_dir / "test" / "good" / f"{i:03d}.png", img)

    # Create test/scratch images + matching masks with a white center block
    for i in range(3):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        img[16:48, 16:48, 0] = 255  # red square in center
        _save_rgb(cat_dir / "test" / "scratch" / f"{i:03d}.png", img)

        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[16:48, 16:48] = 255
        _save_mask(cat_dir / "ground_truth" / "scratch" / f"{i:03d}_mask.png", mask)

    return root


def test_counts_and_sorted_order(tmp_path: Path) -> None:
    root = _make_fake_mvtec(tmp_path, n_train=10)

    train_all = list_train_samples(root, "widget")
    test_all = list_test_samples(root, "widget")

    assert len(train_all) == 10
    assert [s.path.name for s in train_all] == [f"{i:03d}.png" for i in range(10)]
    assert all(s.label == 0 and s.defect_type == "good" and s.mask_path is None for s in train_all)

    assert len(test_all) == 5
    good_test = [s for s in test_all if s.label == 0]
    defect_test = [s for s in test_all if s.label == 1]
    assert len(good_test) == 2
    assert len(defect_test) == 3
    assert all(s.mask_path is None for s in good_test)
    assert all(s.mask_path is not None and s.mask_path.exists() for s in defect_test)


def test_split_no_overlap_and_repeatable(tmp_path: Path) -> None:
    root = _make_fake_mvtec(tmp_path, n_train=10)
    samples = list_train_samples(root, "widget")

    train1, val1 = split_train_val(samples, val_ratio=0.2, seed=42)
    train2, val2 = split_train_val(samples, val_ratio=0.2, seed=42)

    assert len(train1) == 8
    assert len(val1) == 2
    assert {s.path for s in train1}.isdisjoint({s.path for s in val1})
    assert {s.path for s in train1} | {s.path for s in val1} == {s.path for s in samples}

    assert [s.path for s in train1] == [s.path for s in train2]
    assert [s.path for s in val1] == [s.path for s in val2]


def test_dataset_tensors_and_mask_alignment(tmp_path: Path) -> None:
    root = _make_fake_mvtec(tmp_path, n_train=5)
    train_ds, val_ds, test_ds = build_datasets(root, "widget")

    assert len(train_ds) + len(val_ds) == 5
    assert len(test_ds) == 5

    # Good test sample: white image -> tensor values == 1.0 (no ImageNet norm), mask all zeros
    good_item = test_ds[0]
    assert good_item["label"] == 0
    assert good_item["image"].shape == (3, 224, 224)
    assert good_item["image"].dtype == torch.float32
    assert torch.allclose(good_item["image"], torch.ones(3, 224, 224))
    assert good_item["mask"].shape == (1, 224, 224)
    assert torch.equal(good_item["mask"], torch.zeros(1, 224, 224))

    # Defect test sample: red square in center aligns with binary mask == 1
    defect_item = next(test_ds[i] for i in range(len(test_ds)) if test_ds[i]["label"] == 1)
    img = defect_item["image"]
    mask = defect_item["mask"]

    assert img.min().item() >= 0.0 and img.max().item() <= 1.0
    assert set(torch.unique(mask).tolist()).issubset({0.0, 1.0})
    assert mask.sum().item() > 0

    # Where mask is 1, red channel should be high and green/blue channels near 0
    fg = mask[0] > 0.5
    bg = mask[0] < 0.5
    assert img[0][fg].mean().item() > 0.9
    assert img[1][fg].mean().item() < 0.1
    assert img[0][bg].mean().item() < 0.1


def test_missing_mask_and_missing_folder_raise(tmp_path: Path) -> None:
    root = _make_fake_mvtec(tmp_path, n_train=5)

    # Missing category folder
    with pytest.raises(FileNotFoundError):
        list_train_samples(root, "nonexistent")

    # Missing mask file
    missing_mask = root / "widget" / "ground_truth" / "scratch" / "001_mask.png"
    missing_mask.unlink()
    with pytest.raises(FileNotFoundError, match="Missing ground truth mask"):
        list_test_samples(root, "widget")


def test_separate_image_and_mask_sizes_and_grayscale_to_rgb(tmp_path: Path) -> None:
    root = _make_fake_mvtec(tmp_path, n_train=2)
    # Save a grayscale ("L") test image to verify conversion to 3-channel RGB
    gray_path = root / "widget" / "test" / "good" / "000.png"
    Image.fromarray(np.full((64, 64), 128, dtype=np.uint8), mode="L").save(gray_path)

    test_samples = list_test_samples(root, "widget")

    # Defaults remain 256 / 224 for both image and mask
    ds_default = MVTecDataset(test_samples)
    assert ds_default.image_size == 256 and ds_default.crop_size == 224
    assert ds_default.mask_image_size == 256 and ds_default.mask_crop_size == 224
    assert ds_default[0]["image"].shape == (3, 224, 224)
    assert ds_default[0]["mask"].shape == (1, 224, 224)

    # Separate 384/336 image size with 256/224 mask size
    ds_v2 = MVTecDataset(
        test_samples,
        image_size=384,
        crop_size=336,
        mask_image_size=256,
        mask_crop_size=224,
    )
    defect_item = next(ds_v2[i] for i in range(len(ds_v2)) if ds_v2[i]["label"] == 1)
    assert ds_v2[0]["image"].shape == (3, 336, 336)
    assert defect_item["image"].shape == (3, 336, 336)
    assert defect_item["mask"].shape == (1, 224, 224)
