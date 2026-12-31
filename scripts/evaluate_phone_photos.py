"""Evaluate learning a new product from phone photos of real biscuits (v4)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import numpy as np
from PIL import Image

from defect.data import IMAGE_EXTENSIONS
from defect.metrics import evaluate_threshold, image_auroc
from defect.patchcore import PatchCoreExtractor, predict_anomaly
from defect.products import learn_product, load_learned_product, preprocess_photo
from scripts.make_report import _wilson_ci

PRODUCT_NAME = "biscuit_v4"
DEFAULT_DATA_ROOT = Path("data/phone/biscuit")
DEFAULT_OUT_ROOT = Path("outputs/phone")
DEFAULT_RESULTS_ROOT = Path("results/phone")

EXPECTED_COUNTS = {
    "train/good": 30,
    "test/good": 20,
    "test/small": 10,
    "test/big": 10,
}


def _list_sorted_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing directory: {directory}")
    return sorted(
        (
            p
            for p in directory.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda p: p.name,
    )


def _check_no_duplicate_bytes(paths: list[Path]) -> None:
    seen: dict[str, Path] = {}
    for p in paths:
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if digest in seen:
            raise ValueError(
                f"Duplicate byte-identical photos found: {seen[digest]} and {p}"
            )
        seen[digest] = p


def evaluate_rule(auroc: float, detections: int, false_alarms: int) -> dict[str, bool]:
    """Evaluate v4 success rule on unrounded values."""
    auroc_pass = auroc >= 0.85
    detections_pass = detections >= 16
    false_alarms_pass = false_alarms <= 4
    return {
        "auroc_pass": auroc_pass,
        "detections_pass": detections_pass,
        "false_alarms_pass": false_alarms_pass,
        "passed": auroc_pass and detections_pass and false_alarms_pass,
    }


def _save_overlay(
    image_chw: np.ndarray,
    heatmap: np.ndarray,
    vmin: float,
    vmax: float,
    out_path: Path,
) -> None:
    img_hwc = np.transpose(image_chw, (1, 2, 0)).clip(0.0, 1.0)
    denom = vmax - vmin if vmax > vmin else 1.0
    norm = np.clip((heatmap - vmin) / denom, 0.0, 1.0)
    colored = matplotlib.colormaps["jet"](norm)[..., :3]
    blended = (0.5 * img_hwc + 0.5 * colored).clip(0.0, 1.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((blended * 255.0).astype(np.uint8)).save(out_path)


def _build_report_md(payload: dict[str, object]) -> str:
    ev = payload["threshold_eval"]
    det_lo, det_hi = ev["detections_wilson_95"]
    fa_lo, fa_hi = ev["false_alarms_wilson_95"]
    per_group = payload["per_group"]
    rule = payload["rule"]

    lines: list[str] = []
    lines.append("# Evaluation Report v4: Real Biscuits, Phone Photos")
    lines.append("")
    lines.append("## Summary Metrics")
    lines.append("")
    lines.append(f"- **Image AUROC**: {payload['image_auroc']:.4f}")
    lines.append(f"- **Learned Threshold**: {payload['threshold']:.6f}")
    lines.append(
        f"- **Detections (TP / Defect)**: {ev['tp']}/{ev['n_defect']} "
        f"({100.0 * ev['recall']:.1f}%, 95% Wilson CI [{100.0 * det_lo:.1f}%, {100.0 * det_hi:.1f}%])"
    )
    lines.append(
        f"- **False Alarms (FP / Good)**: {ev['fp']}/{ev['n_good']} "
        f"({100.0 * ev['false_alarm_rate']:.1f}%, 95% Wilson CI [{100.0 * fa_lo:.1f}%, {100.0 * fa_hi:.1f}%])"
    )
    lines.append(f"- **Learn Time**: {payload['learn_time_sec']:.2f}s")
    lines.append("")
    lines.append("## Detections by Damage Size")
    lines.append("")
    lines.append("| Group | Detected | Total | Rate |")
    lines.append("|---|---:|---:|---:|")
    for grp in ("small", "big"):
        g = per_group[grp]
        rate = 100.0 * (g["detected"] / g["total"])
        lines.append(f"| {grp} | {g['detected']} | {g['total']} | {rate:.1f}% |")

    lines.append("")
    lines.append("## Misses and False Alarms")
    lines.append("")
    lines.append("### Misses (Damaged Marked OK)")
    misses = payload["misses"]
    if misses:
        for item in misses:
            lines.append(f"- `{item['group']}/{item['file']}`: score={item['score']:.6f} (threshold={payload['threshold']:.6f})")
    else:
        lines.append("- None")

    lines.append("")
    lines.append("### False Alarms (Good Marked DEFECT)")
    false_alarms = payload["false_alarms"]
    if false_alarms:
        for item in false_alarms:
            lines.append(f"- `{item['group']}/{item['file']}`: score={item['score']:.6f} (threshold={payload['threshold']:.6f})")
    else:
        lines.append("- None")

    lines.append("")
    lines.append("## Success Rule (`EVALUATION_PLAN_V4.md`)")
    lines.append("")
    lines.append(
        f"1. **Image AUROC >= 0.85**: {'PASS' if rule['auroc_pass'] else 'FAIL'} ({payload['image_auroc']:.4f})"
    )
    lines.append(
        f"2. **Detections >= 16 of 20**: {'PASS' if rule['detections_pass'] else 'FAIL'} ({ev['tp']}/{ev['n_defect']})"
    )
    lines.append(
        f"3. **False Alarms <= 4 of 20**: {'PASS' if rule['false_alarms_pass'] else 'FAIL'} ({ev['fp']}/{ev['n_good']})"
    )
    lines.append("")
    lines.append(f"**Overall Verdict**: **{'PASS' if rule['passed'] else 'FAIL'}**")
    lines.append("")
    return "\n".join(lines)


def run(
    data_root: Path | str = DEFAULT_DATA_ROOT,
    out_root: Path | str = DEFAULT_OUT_ROOT,
    results_root: Path | str = DEFAULT_RESULTS_ROOT,
    extractor: PatchCoreExtractor | None = None,
) -> dict[str, object]:
    """Run the v4 phone-photo biscuit evaluation."""
    data_root = Path(data_root)
    out_root = Path(out_root)
    results_root = Path(results_root)

    # Check existing outputs/results before any work
    prod_dir = out_root / PRODUCT_NAME
    out_heatmaps_dir = out_root / "heatmaps"
    res_heatmaps_dir = results_root / "heatmaps"
    json_path = results_root / "biscuit.json"
    csv_path = results_root / "biscuit_scores.csv"
    report_path = results_root / "REPORT_V4.md"

    for p in (prod_dir, out_heatmaps_dir, res_heatmaps_dir, json_path, csv_path, report_path):
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite existing path: {p}")

    # Load and validate folder counts
    train_good = _list_sorted_images(data_root / "train" / "good")
    test_good = _list_sorted_images(data_root / "test" / "good")
    test_small = _list_sorted_images(data_root / "test" / "small")
    test_big = _list_sorted_images(data_root / "test" / "big")

    actual_counts = {
        "train/good": len(train_good),
        "test/good": len(test_good),
        "test/small": len(test_small),
        "test/big": len(test_big),
    }
    if actual_counts != EXPECTED_COUNTS:
        raise ValueError(
            f"Unexpected image counts: got {actual_counts}, expected {EXPECTED_COUNTS}."
        )

    all_paths = train_good + test_good + test_small + test_big
    _check_no_duplicate_bytes(all_paths)

    if extractor is None:
        extractor = PatchCoreExtractor(pretrained=True).to("cpu")
    extractor.eval()

    t0 = time.perf_counter()
    learn_product(PRODUCT_NAME, train_good, products_root=out_root, extractor=extractor)
    learn_time_sec = time.perf_counter() - t0

    loaded = load_learned_product(PRODUCT_NAME, products_root=out_root)
    memory_bank = loaded["memory_bank"]
    threshold = float(loaded["threshold"])
    vmin = float(loaded["vmin"])
    vmax = float(loaded["vmax"])

    test_items: list[tuple[str, int, Path]] = (
        [("good", 0, p) for p in test_good]
        + [("small", 1, p) for p in test_small]
        + [("big", 1, p) for p in test_big]
    )

    out_heatmaps_dir.mkdir(parents=True, exist_ok=True)
    res_heatmaps_dir.mkdir(parents=True, exist_ok=True)

    labels: list[int] = []
    scores: list[float] = []
    csv_rows: list[list[object]] = []
    misses: list[dict[str, object]] = []
    false_alarms: list[dict[str, object]] = []
    per_group = {
        "small": {"detected": 0, "total": 0},
        "big": {"detected": 0, "total": 0},
    }

    for group, label, img_path in test_items:
        tensor = preprocess_photo(img_path, image_size=256, crop_size=224)
        heatmap, score = predict_anomaly(
            extractor,
            memory_bank,
            tensor,
            sigma=4.0,
            image_size=224,
        )
        verdict = "DEFECT" if score > threshold else "OK"

        labels.append(label)
        scores.append(score)

        overlay_name = f"{group}_{img_path.stem}_{verdict}.png"
        overlay_path = out_heatmaps_dir / overlay_name
        _save_overlay(tensor.numpy(), heatmap, vmin=vmin, vmax=vmax, out_path=overlay_path)

        is_miss = label == 1 and verdict == "OK"
        is_false_alarm = label == 0 and verdict == "DEFECT"
        if is_miss:
            shutil.copy2(overlay_path, res_heatmaps_dir / overlay_name)
            misses.append({"file": img_path.name, "group": group, "score": score, "heatmap": overlay_name})
        elif is_false_alarm:
            shutil.copy2(overlay_path, res_heatmaps_dir / overlay_name)
            false_alarms.append({"file": img_path.name, "group": group, "score": score, "heatmap": overlay_name})

        if group in per_group:
            per_group[group]["total"] += 1
            if verdict == "DEFECT":
                per_group[group]["detected"] += 1

        csv_rows.append([img_path.name, group, label, f"{score:.8f}", f"{threshold:.8f}", verdict])

    auroc = image_auroc(labels, scores)
    ev = evaluate_threshold(labels, scores, threshold)
    det_lo, det_hi = _wilson_ci(int(ev["tp"]), int(ev["n_defect"]))
    fa_lo, fa_hi = _wilson_ci(int(ev["fp"]), int(ev["n_good"]))
    ev["detections_wilson_95"] = [det_lo, det_hi]
    ev["false_alarms_wilson_95"] = [fa_lo, fa_hi]

    rule = evaluate_rule(auroc, int(ev["tp"]), int(ev["fp"]))

    payload: dict[str, object] = {
        "product": PRODUCT_NAME,
        "counts": actual_counts,
        "threshold": threshold,
        "image_auroc": auroc,
        "threshold_eval": ev,
        "per_group": per_group,
        "misses": misses,
        "false_alarms": false_alarms,
        "learn_time_sec": learn_time_sec,
        "rule": rule,
    }

    results_root.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "group", "label", "score", "threshold", "verdict"])
        writer.writerows(csv_rows)

    report_path.write_text(_build_report_md(payload), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate PatchCore on real biscuit phone photos (v4).")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_ROOT)
    args = parser.parse_args()
    run(data_root=args.data_root, out_root=args.out, results_root=args.results)


if __name__ == "__main__":
    main()
