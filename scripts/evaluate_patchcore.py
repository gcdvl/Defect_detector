"""Evaluate PatchCore on MVTec AD test split."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from defect.data import MVTecDataset, list_test_samples
from defect.metrics import (
    deployable_threshold,
    evaluate_threshold,
    far_at_recall,
    image_auroc,
    pixel_ap,
    pixel_auroc,
)
from defect.patchcore import PatchCoreExtractor, compute_heatmap, score_image

DATA_ROOT = Path("data/mvtec")
N_WARMUP = 5


def _load_val_scores(val_scores_path: Path) -> list[float]:
    if not val_scores_path.is_file():
        raise FileNotFoundError(f"Missing val_scores.csv: {val_scores_path}")
    scores: list[float] = []
    with val_scores_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            scores.append(float(row["score"]))
    return scores


def load_memory_bank(bank_path: Path, resize: int, crop: int, device: torch.device) -> torch.Tensor:
    """Load saved memory bank and verify its resize/crop matches evaluation settings."""
    if not bank_path.is_file():
        raise FileNotFoundError(f"Missing memory bank: {bank_path}")
    loaded = torch.load(bank_path, map_location=device, weights_only=True)
    if isinstance(loaded, dict) and "memory_bank" in loaded:
        bank_resize = int(loaded["resize"])
        bank_crop = int(loaded["crop"])
        memory_bank = loaded["memory_bank"]
    elif isinstance(loaded, torch.Tensor):
        # Old v1 banks without metadata were built at 256/224.
        bank_resize = 256
        bank_crop = 224
        memory_bank = loaded
    else:
        raise ValueError(f"Unrecognized memory bank format in {bank_path}")

    if (resize, crop) != (bank_resize, bank_crop):
        raise ValueError(
            f"Size mismatch: evaluation (--resize {resize}, --crop {crop}) does not match "
            f"memory bank (resize={bank_resize}, crop={bank_crop}) in {bank_path}."
        )
    return memory_bank


def evaluate(category: str, out_root: Path, resize: int = 256, crop: int = 224) -> dict:
    if (resize, crop) != (256, 224) and out_root.resolve() == Path("outputs/patchcore").resolve():
        raise ValueError(
            "Refusing to evaluate non-256/224 run in v1 directory outputs/patchcore. "
            "Pass a separate --out directory (e.g. outputs/patchcore_v2/input336)."
        )
    out_dir = out_root / category
    bank_path = out_dir / "memory_bank.pt"
    val_scores_path = out_dir / "val_scores.csv"

    device = torch.device("cpu")
    memory_bank = load_memory_bank(bank_path, resize=resize, crop=crop, device=device)
    extractor = PatchCoreExtractor(pretrained=True).to(device)

    val_scores = _load_val_scores(val_scores_path)
    dep_thresh = deployable_threshold(val_scores)

    test_samples = list_test_samples(DATA_ROOT, category)
    test_ds = MVTecDataset(
        test_samples,
        image_size=resize,
        crop_size=crop,
        mask_image_size=256,
        mask_crop_size=224,
    )

    # Warm-up on CPU (batch size 1, image tensor -> heatmap, excluding disk loading).
    n_warmup = min(N_WARMUP, len(test_ds))
    for i in range(n_warmup):
        warmup_img = test_ds[i]["image"]
        _ = compute_heatmap(extractor, memory_bank, warmup_img, sigma=4.0)

    labels: list[int] = []
    scores: list[float] = []
    masks: list[np.ndarray] = []
    heatmaps: list[np.ndarray] = []
    timings_sec: list[float] = []
    rows: list[list[object]] = []

    for i in range(len(test_ds)):
        item = test_ds[i]
        image_tensor = item["image"]

        t0 = time.perf_counter()
        heatmap = compute_heatmap(extractor, memory_bank, image_tensor, sigma=4.0)
        elapsed = time.perf_counter() - t0

        score = score_image(heatmap)
        timings_sec.append(elapsed)
        labels.append(int(item["label"]))
        scores.append(score)
        masks.append(item["mask"][0].numpy().astype(np.uint8))
        heatmaps.append(heatmap.astype(np.float32))
        rows.append([item["path"], int(item["label"]), item["defect_type"], f"{score:.8f}"])

    heatmaps_arr = np.stack(heatmaps, axis=0)
    masks_arr = np.stack(masks, axis=0)

    with (out_dir / "scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "label", "defect_type", "score"])
        writer.writerows(rows)

    np.save(out_dir / "heatmaps.npy", heatmaps_arr)

    metrics = {
        "category": category,
        "resize": resize,
        "crop": crop,
        "image_auroc": image_auroc(labels, scores),
        "pixel_auroc": pixel_auroc(masks_arr, heatmaps_arr),
        "pixel_ap": pixel_ap(masks_arr, heatmaps_arr),
        "far_at_95_recall": far_at_recall(labels, scores, target=0.95),
        "deployable_threshold": evaluate_threshold(labels, scores, dep_thresh),
        "inference_time_sec": {
            "median": float(statistics.median(timings_sec)),
            "n_warmup": n_warmup,
            "n_timed": len(timings_sec),
        },
    }

    with (out_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PatchCore on MVTec AD.")
    parser.add_argument("--category", required=True, help="MVTec category (e.g. bottle, carpet, transistor)")
    parser.add_argument("--out", type=Path, default=Path("outputs/patchcore"), help="Output directory (default: outputs/patchcore)")
    parser.add_argument("--resize", type=int, default=256, help="Input image resize size (default: 256)")
    parser.add_argument("--crop", type=int, default=224, help="Input image center crop size (default: 224)")
    args = parser.parse_args()
    evaluate(args.category, args.out, resize=args.resize, crop=args.crop)


if __name__ == "__main__":
    main()
