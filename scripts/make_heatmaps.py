"""Generate 3-panel heatmap review PNGs, worst-case copies, and summary CSV from saved outputs."""

from __future__ import annotations

import csv
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from defect.data import MVTecDataset, list_test_samples

DATA_ROOT = Path("data/mvtec")
OUTPUTS_ROOT = Path("outputs")
RESULTS_ROOT = Path("results")
REVIEW_ROOT = OUTPUTS_ROOT / "heatmaps_review"

MODELS = ("ae", "patchcore")
CATEGORIES = ("bottle", "carpet", "transistor")


def _load_scores_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing scores.csv: {path}")
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _load_results_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing results JSON: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _outcome(label: int, score: float, threshold: float) -> str:
    pred_defect = score > threshold
    if label == 1 and pred_defect:
        return "TP"
    if label == 1 and not pred_defect:
        return "FN"
    if label == 0 and pred_defect:
        return "FP"
    return "TN"


def _save_panel_png(
    image_hwc: np.ndarray,
    mask_hw: np.ndarray,
    heatmap_hw: np.ndarray,
    *,
    vmin: float,
    vmax: float,
    title: str,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)

    axes[0].imshow(image_hwc)
    axes[0].set_title("Input")
    axes[0].axis("off")

    axes[1].imshow(mask_hw, cmap="gray", vmin=0.0, vmax=1.0)
    axes[1].set_title("Ground-Truth Mask")
    axes[1].axis("off")

    axes[2].imshow(image_hwc)
    im = axes[2].imshow(heatmap_hw, cmap="jet", alpha=0.5, vmin=vmin, vmax=vmax)
    axes[2].set_title("Heatmap Overlay")
    axes[2].axis("off")

    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    fig.suptitle(title, fontsize=11)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    REVIEW_ROOT.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, object]] = []

    for model in MODELS:
        for category in CATEGORIES:
            model_out_dir = OUTPUTS_ROOT / model / category
            heatmaps_path = model_out_dir / "heatmaps.npy"
            scores_csv_path = model_out_dir / "scores.csv"
            results_json_path = RESULTS_ROOT / model / f"{category}.json"

            if not heatmaps_path.is_file():
                raise FileNotFoundError(f"Missing heatmaps.npy: {heatmaps_path}")

            heatmaps = np.load(heatmaps_path)
            scores_rows = _load_scores_csv(scores_csv_path)
            results = _load_results_json(results_json_path)

            test_samples = list_test_samples(DATA_ROOT, category)
            test_ds = MVTecDataset(test_samples)

            if len(heatmaps) != len(scores_rows) or len(heatmaps) != len(test_ds):
                raise ValueError(
                    f"[{model}/{category}] Count mismatch: "
                    f"heatmaps={len(heatmaps)}, scores.csv={len(scores_rows)}, test_ds={len(test_ds)}"
                )

            dep = results["deployable_threshold"]
            threshold = float(dep["threshold"])

            vmin = float(heatmaps.min())
            vmax = float(heatmaps.max())

            cat_review_dir = REVIEW_ROOT / model / category
            all_dir = cat_review_dir / "all"
            worst_dir = cat_review_dir / "worst"
            for old_dir in (all_dir, worst_dir):
                if old_dir.exists():
                    shutil.rmtree(old_dir)
                old_dir.mkdir(parents=True, exist_ok=True)

            counts = {"TP": 0, "FN": 0, "FP": 0, "TN": 0}
            cat_records: list[dict[str, object]] = []

            for i in range(len(test_ds)):
                sample = test_samples[i]
                row = scores_rows[i]

                if Path(row["path"]) != sample.path:
                    raise ValueError(
                        f"[{model}/{category}] Path mismatch at index {i}: "
                        f"scores.csv={row['path']} != dataset={sample.path}"
                    )
                if int(row["label"]) != sample.label or row["defect_type"] != sample.defect_type:
                    raise ValueError(
                        f"[{model}/{category}] Metadata mismatch at index {i}: "
                        f"scores.csv=({row['label']}, {row['defect_type']}) != "
                        f"dataset=({sample.label}, {sample.defect_type})"
                    )

                score = float(row["score"])
                heatmap = heatmaps[i]
                heatmap_max = float(np.max(heatmap))
                if not np.isclose(heatmap_max, score, rtol=1e-5, atol=1e-6):
                    raise ValueError(
                        f"[{model}/{category}] Score mismatch at index {i} ({sample.path}): "
                        f"heatmap max={heatmap_max:.8f} != scores.csv={score:.8f}"
                    )

                item = test_ds[i]
                image_hwc = item["image"].permute(1, 2, 0).numpy()
                mask_hw = item["mask"][0].numpy()

                outcome = _outcome(sample.label, score, threshold)
                counts[outcome] += 1

                png_name = f"{i:03d}_{sample.defect_type}_{sample.path.stem}_{outcome}.png"
                png_path = all_dir / png_name
                title = (
                    f"{model}/{category} | {sample.defect_type}/{sample.path.name} | "
                    f"score={score:.6f} | thr={threshold:.6f} | {outcome}"
                )
                _save_panel_png(
                    image_hwc,
                    mask_hw,
                    heatmap,
                    vmin=vmin,
                    vmax=vmax,
                    title=title,
                    out_path=png_path,
                )

                rec = {
                    "model": model,
                    "category": category,
                    "path": str(sample.path),
                    "defect_type": sample.defect_type,
                    "label": sample.label,
                    "score": score,
                    "threshold": threshold,
                    "outcome": outcome,
                    "png_path": str(png_path),
                }
                cat_records.append(rec)
                summary_rows.append(rec)

            # Verify counts against saved results/ JSON.
            expected = (int(dep["tp"]), int(dep["fp"]), int(dep["tn"]), int(dep["fn"]))
            actual = (counts["TP"], counts["FP"], counts["TN"], counts["FN"])
            if actual != expected:
                raise ValueError(
                    f"[{model}/{category}] Count mismatch vs {results_json_path}: "
                    f"actual (TP,FP,TN,FN)={actual} != expected={expected}"
                )

            # Copy 5 lowest-scoring misses (FN) and 5 highest-scoring false alarms (FP).
            misses = sorted(
                (r for r in cat_records if r["outcome"] == "FN"),
                key=lambda r: float(r["score"]),
            )[:5]
            false_alarms = sorted(
                (r for r in cat_records if r["outcome"] == "FP"),
                key=lambda r: float(r["score"]),
                reverse=True,
            )[:5]

            for rank, r in enumerate(misses, start=1):
                src = Path(str(r["png_path"]))
                shutil.copy2(src, worst_dir / f"miss_{rank:02d}_{src.name}")
            for rank, r in enumerate(false_alarms, start=1):
                src = Path(str(r["png_path"]))
                shutil.copy2(src, worst_dir / f"fa_{rank:02d}_{src.name}")

            n_defect = counts["TP"] + counts["FN"]
            n_good = counts["TN"] + counts["FP"]
            print(
                f"{model}/{category}: detections={counts['TP']}/{n_defect}, "
                f"false_alarms={counts['FP']}/{n_good} "
                f"(TP={counts['TP']}, FN={counts['FN']}, FP={counts['FP']}, TN={counts['TN']})"
            )

    summary_path = REVIEW_ROOT / "summary.csv"
    fieldnames = [
        "model",
        "category",
        "path",
        "defect_type",
        "label",
        "score",
        "threshold",
        "outcome",
        "png_path",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Wrote {len(summary_rows)} rows to {summary_path.as_posix()}")


if __name__ == "__main__":
    main()
