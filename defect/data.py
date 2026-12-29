"""MVTec AD dataset listing, deterministic train/val splitting, and PyTorch Dataset."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class Sample:
    """Metadata for a single MVTec AD image sample."""

    path: Path
    label: int  # 0 = good, 1 = defect
    defect_type: str
    mask_path: Path | None


def _list_images(directory: Path) -> list[Path]:
    """Return sorted image file paths inside a directory."""
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing directory: {directory}")
    images = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise FileNotFoundError(f"No image files found in directory: {directory}")
    return images


def list_train_samples(root: str | Path, category: str) -> list[Sample]:
    """List sorted train/good samples for an MVTec AD category."""
    category_dir = Path(root) / category
    if not category_dir.is_dir():
        raise FileNotFoundError(f"Missing category directory: {category_dir}")

    train_good_dir = category_dir / "train" / "good"
    if not train_good_dir.is_dir():
        raise FileNotFoundError(f"Missing train/good directory: {train_good_dir}")

    return [
        Sample(path=p, label=0, defect_type="good", mask_path=None)
        for p in _list_images(train_good_dir)
    ]


def list_test_samples(root: str | Path, category: str) -> list[Sample]:
    """List sorted test samples (with validated mask paths for defects) for a category."""
    category_dir = Path(root) / category
    if not category_dir.is_dir():
        raise FileNotFoundError(f"Missing category directory: {category_dir}")

    test_dir = category_dir / "test"
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Missing test directory: {test_dir}")

    type_dirs = sorted(d for d in test_dir.iterdir() if d.is_dir())
    if not type_dirs:
        raise FileNotFoundError(f"No test subdirectories found in: {test_dir}")

    samples: list[Sample] = []
    for type_dir in type_dirs:
        defect_type = type_dir.name
        images = _list_images(type_dir)

        if defect_type == "good":
            for img_path in images:
                samples.append(
                    Sample(path=img_path, label=0, defect_type="good", mask_path=None)
                )
        else:
            gt_dir = category_dir / "ground_truth" / defect_type
            if not gt_dir.is_dir():
                raise FileNotFoundError(
                    f"Missing ground_truth directory for defect type '{defect_type}': {gt_dir}"
                )
            for img_path in images:
                mask_path = gt_dir / f"{img_path.stem}_mask.png"
                if not mask_path.is_file():
                    raise FileNotFoundError(
                        f"Missing ground truth mask for {img_path}: expected {mask_path}"
                    )
                samples.append(
                    Sample(
                        path=img_path,
                        label=1,
                        defect_type=defect_type,
                        mask_path=mask_path,
                    )
                )

    return samples


def split_train_val(
    samples: Sequence[Sample],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[Sample], list[Sample]]:
    """Deterministically split samples into non-overlapping train and validation lists."""
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio}")

    n_total = len(samples)
    indices = list(range(n_total))
    rng = random.Random(seed)
    rng.shuffle(indices)

    n_val = int(round(n_total * val_ratio))
    val_indices = set(indices[:n_val])

    train_samples = [s for i, s in enumerate(samples) if i not in val_indices]
    val_samples = [s for i, s in enumerate(samples) if i in val_indices]
    return train_samples, val_samples


class MVTecDataset(Dataset):
    """PyTorch Dataset for MVTec AD images and binary defect masks."""

    def __init__(
        self,
        samples: Sequence[Sample],
        image_size: int = 256,
        crop_size: int = 224,
        mask_image_size: int | None = None,
        mask_crop_size: int | None = None,
    ) -> None:
        self.samples = list(samples)
        self.image_size = image_size
        self.crop_size = crop_size
        self.mask_image_size = image_size if mask_image_size is None else mask_image_size
        self.mask_crop_size = crop_size if mask_crop_size is None else mask_crop_size

    def __len__(self) -> int:
        return len(self.samples)

    def _transform_image(self, path: Path) -> torch.Tensor:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            resized = TF.resize(
                rgb,
                [self.image_size, self.image_size],
                interpolation=InterpolationMode.BILINEAR,
            )
            cropped = TF.center_crop(resized, [self.crop_size, self.crop_size])
            return TF.to_tensor(cropped)

    def _transform_mask(self, mask_path: Path | None) -> torch.Tensor:
        if mask_path is None:
            return torch.zeros((1, self.mask_crop_size, self.mask_crop_size), dtype=torch.float32)

        with Image.open(mask_path) as mask_img:
            gray = mask_img.convert("L")
            resized = TF.resize(
                gray,
                [self.mask_image_size, self.mask_image_size],
                interpolation=InterpolationMode.NEAREST,
            )
            cropped = TF.center_crop(resized, [self.mask_crop_size, self.mask_crop_size])
            tensor = TF.pil_to_tensor(cropped)
            return (tensor > 0).to(torch.float32)

    def __getitem__(self, index: int) -> dict[str, object]:
        sample = self.samples[index]
        image = self._transform_image(sample.path)
        mask = self._transform_mask(sample.mask_path)
        return {
            "image": image,
            "mask": mask,
            "label": sample.label,
            "defect_type": sample.defect_type,
            "path": str(sample.path),
        }


def build_datasets(
    root: str | Path,
    category: str,
    val_ratio: float = 0.2,
    seed: int = 42,
    image_size: int = 256,
    crop_size: int = 224,
    mask_image_size: int | None = None,
    mask_crop_size: int | None = None,
) -> tuple[MVTecDataset, MVTecDataset, MVTecDataset]:
    """Build (train, val, test) MVTecDataset instances for a category."""
    train_all = list_train_samples(root, category)
    train_samples, val_samples = split_train_val(train_all, val_ratio=val_ratio, seed=seed)
    test_samples = list_test_samples(root, category)
    return (
        MVTecDataset(
            train_samples,
            image_size=image_size,
            crop_size=crop_size,
            mask_image_size=mask_image_size,
            mask_crop_size=mask_crop_size,
        ),
        MVTecDataset(
            val_samples,
            image_size=image_size,
            crop_size=crop_size,
            mask_image_size=mask_image_size,
            mask_crop_size=mask_crop_size,
        ),
        MVTecDataset(
            test_samples,
            image_size=image_size,
            crop_size=crop_size,
            mask_image_size=mask_image_size,
            mask_crop_size=mask_crop_size,
        ),
    )
