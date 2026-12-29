"""Build PatchCore memory bank from MVTec AD train/good split and score validation images."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader

from defect.data import MVTecDataset, list_train_samples, split_train_val
from defect.patchcore import PatchCoreExtractor, greedy_coreset, predict_anomaly

DATA_ROOT = Path("data/mvtec")
SEED = 42
BATCH_SIZE = 16
CORESET_RATIO = 0.1


def train(category: str, out_root: Path, resize: int = 256, crop: int = 224) -> Path:
    if (resize, crop) != (256, 224) and out_root.resolve() == Path("outputs/patchcore").resolve():
        raise ValueError(
            "Refusing to write non-256/224 run into v1 directory outputs/patchcore. "
            "Pass a separate --out directory (e.g. outputs/patchcore_v2/input336)."
        )
    t0 = time.perf_counter()
    device = torch.device("cpu")

    # Load ONLY train/good and split into train/val; never touch test data here.
    train_all = list_train_samples(DATA_ROOT, category)
    train_samples, val_samples = split_train_val(train_all, val_ratio=0.2, seed=SEED)
    train_ds = MVTecDataset(
        train_samples,
        image_size=resize,
        crop_size=crop,
        mask_image_size=256,
        mask_crop_size=224,
    )
    val_ds = MVTecDataset(
        val_samples,
        image_size=resize,
        crop_size=crop,
        mask_image_size=256,
        mask_crop_size=224,
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False)

    extractor = PatchCoreExtractor(pretrained=True).to(device)
    patch_batches: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in train_loader:
            x = batch["image"].to(device)
            feat_map = extractor(x)  # (B, C, H_p, W_p)
            b, c, h_p, w_p = feat_map.shape
            patches = feat_map.permute(0, 2, 3, 1).reshape(b * h_p * w_p, c)
            patch_batches.append(patches.cpu())

    all_patches = torch.cat(patch_batches, dim=0)
    memory_bank = greedy_coreset(all_patches, ratio=CORESET_RATIO, seed=SEED)

    out_dir = out_root / category
    out_dir.mkdir(parents=True, exist_ok=True)
    bank_path = out_dir / "memory_bank.pt"
    val_scores_path = out_dir / "val_scores.csv"

    torch.save({"memory_bank": memory_bank, "resize": resize, "crop": crop}, bank_path)

    with val_scores_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "score"])
        for idx in range(len(val_ds)):
            item = val_ds[idx]
            _, score = predict_anomaly(extractor, memory_bank, item["image"], sigma=4.0)
            writer.writerow([item["path"], f"{score:.8f}"])

    elapsed = time.perf_counter() - t0
    print(
        f"[{category}] patches={all_patches.shape[0]} -> bank={memory_bank.shape[0]} "
        f"saved to {out_dir.as_posix()} in {elapsed:.2f}s"
    )
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PatchCore memory bank for MVTec AD.")
    parser.add_argument("--category", required=True, help="MVTec category (e.g. bottle, carpet, transistor)")
    parser.add_argument("--out", type=Path, default=Path("outputs/patchcore"), help="Output directory (default: outputs/patchcore)")
    parser.add_argument("--resize", type=int, default=256, help="Input image resize size (default: 256)")
    parser.add_argument("--crop", type=int, default=224, help="Input image center crop size (default: 224)")
    args = parser.parse_args()
    train(args.category, args.out, resize=args.resize, crop=args.crop)


if __name__ == "__main__":
    main()
