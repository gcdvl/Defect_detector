"""Verify MVTec AD data loading, check for empty cropped masks, and save overlays."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image

from defect.data import build_datasets

DATA_ROOT = Path("data/mvtec")
OVERLAY_DIR = Path("outputs/overlays")
CATEGORIES = ("bottle", "carpet", "transistor")


def save_overlay(image_tensor, mask_tensor, out_path: Path) -> None:
    """Save an RGB image with its binary defect mask overlaid in red."""
    img_np = (image_tensor.permute(1, 2, 0).numpy() * 255.0).clip(0, 255).astype(np.float32)
    mask_np = mask_tensor[0].numpy() > 0.5

    overlay = img_np.copy()
    red = np.array([255.0, 0.0, 0.0], dtype=np.float32)
    overlay[mask_np] = 0.55 * img_np[mask_np] + 0.45 * red

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay.astype(np.uint8), mode="RGB").save(out_path)


def main() -> None:
    OVERLAY_DIR.mkdir(parents=True, exist_ok=True)
    for old_png in OVERLAY_DIR.glob("*.png"):
        old_png.unlink()

    saved_overlays = 0

    for category in CATEGORIES:
        train_ds, val_ds, test_ds = build_datasets(DATA_ROOT, category)
        n_masks = sum(1 for s in test_ds.samples if s.mask_path is not None)

        empty_mask_paths: list[str] = []
        seen_defect_types: set[str] = set()
        for idx in range(len(test_ds)):
            item = test_ds[idx]
            if item["label"] == 1:
                if item["mask"].sum().item() == 0:
                    empty_mask_paths.append(f"{item['defect_type']}/{Path(item['path']).name}")
                defect_type = str(item["defect_type"])
                if defect_type not in seen_defect_types:
                    seen_defect_types.add(defect_type)
                    out_name = f"{category}_{defect_type}_{Path(item['path']).stem}.png"
                    save_overlay(item["image"], item["mask"], OVERLAY_DIR / out_name)
                    saved_overlays += 1

        print(
            f"{category}: train={len(train_ds)}, val={len(val_ds)}, "
            f"test={len(test_ds)}, masks={n_masks}"
        )
        if empty_mask_paths:
            print(f"  empty masks after crop ({len(empty_mask_paths)}): {empty_mask_paths}")
        else:
            print("  empty masks after crop: none")

    print(f"Saved {saved_overlays} overlays to {OVERLAY_DIR.as_posix()}/")


if __name__ == "__main__":
    main()
