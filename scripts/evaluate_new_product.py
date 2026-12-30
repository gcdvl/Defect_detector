"""Evaluate learning a new product from 40 good photos across 5 random seeds (v3)."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from defect.data import list_test_samples, list_train_samples
from defect.metrics import evaluate_threshold, image_auroc
from defect.patchcore import PatchCoreExtractor, predict_anomaly
from defect.products import learn_product, load_learned_product, preprocess_photo

CATEGORY = "hazelnut"
SEEDS = (42, 43, 44, 45, 46)
N_PHOTOS = 40
N_WARMUP = 5

DEFAULT_DATA_ROOT = Path("data/mvtec")
DEFAULT_OUT_ROOT = Path("outputs/learn40")
DEFAULT_RESULTS_ROOT = Path("results/learn40")


def pick_photos(
    data_root: str | Path,
    category: str,
    seed: int,
    n_photos: int = N_PHOTOS,
) -> list[Path]:
    """Deterministically sample `n_photos` from sorted `train/good` image paths."""
    samples = list_train_samples(data_root, category)
    paths = [s.path for s in samples]
    if len(paths) < n_photos:
        raise ValueError(
            f"Need at least {n_photos} train/good photos for '{category}', found {len(paths)}."
        )
    return random.Random(seed).sample(paths, n_photos)


def evaluate_rule(
    mean_auroc: float,
    mean_recall: float,
    mean_far: float,
) -> dict[str, bool]:
    """Evaluate the v3 success rule on unrounded 5-seed means."""
    auroc_pass = mean_auroc >= 0.90
    recall_pass = mean_recall >= 0.80
    far_pass = mean_far <= 0.20
    return {
        "auroc_pass": auroc_pass,
        "recall_pass": recall_pass,
        "far_pass": far_pass,
        "passed": auroc_pass and recall_pass and far_pass,
    }


def _stat_summary(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": float(statistics.mean(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _build_report_md(
    category: str,
    seed_results: list[dict[str, object]],
    summary: dict[str, dict[str, float]],
    rule: dict[str, bool],
) -> str:
    lines: list[str] = []
    lines.append(f"# Evaluation Report v3: Learning `{category}` From {N_PHOTOS} Good Photos")
    lines.append("")
    lines.append("## Per-Seed Results")
    lines.append("")
    lines.append(
        "| Seed | Image AUROC | Detections (TP/Defect) | False Alarms (FP/Good) | "
        "Learn Time (s) | Median Check Time (ms) |"
    )
    lines.append("|---:|---:|---:|---:|---:|---:|")

    for sr in seed_results:
        ev = sr["threshold_eval"]
        lines.append(
            f"| {sr['seed']} | {sr['image_auroc']:.4f} | "
            f"{ev['tp']}/{ev['n_defect']} ({100.0 * ev['recall']:.1f}%) | "
            f"{ev['fp']}/{ev['n_good']} ({100.0 * ev['false_alarm_rate']:.1f}%) | "
            f"{sr['learn_time_sec']:.2f} | {1000.0 * sr['median_infer_sec']:.2f} |"
        )

    lines.append("")
    lines.append("## Summary Across Seeds (Mean / Min / Max)")
    lines.append("")
    lines.append("| Metric | Mean | Min | Max |")
    lines.append("|---|---:|---:|---:|")
    lines.append(
        f"| Image AUROC | {summary['image_auroc']['mean']:.4f} | "
        f"{summary['image_auroc']['min']:.4f} | {summary['image_auroc']['max']:.4f} |"
    )
    lines.append(
        f"| Recall (Detections) | {100.0 * summary['recall']['mean']:.1f}% | "
        f"{100.0 * summary['recall']['min']:.1f}% | {100.0 * summary['recall']['max']:.1f}% |"
    )
    lines.append(
        f"| False Alarm Rate | {100.0 * summary['false_alarm_rate']['mean']:.1f}% | "
        f"{100.0 * summary['false_alarm_rate']['min']:.1f}% | {100.0 * summary['false_alarm_rate']['max']:.1f}% |"
    )

    lines.append("")
    lines.append("## Detections by Defect Type")
    lines.append("")
    defect_types = sorted(seed_results[0]["per_defect_type"].keys())
    header = "| Seed | " + " | ".join(defect_types) + " |"
    sep = "|---:|" + "|".join("---:" for _ in defect_types) + "|"
    lines.append(header)
    lines.append(sep)
    for sr in seed_results:
        pdt = sr["per_defect_type"]
        cells = [
            f"{pdt[dt]['detected']}/{pdt[dt]['total']}"
            for dt in defect_types
        ]
        lines.append(f"| {sr['seed']} | " + " | ".join(cells) + " |")

    lines.append("")
    lines.append("## Success Rule (`EVALUATION_PLAN_V3.md`)")
    lines.append("")
    lines.append(
        f"1. **Mean Image AUROC >= 0.90**: {'PASS' if rule['auroc_pass'] else 'FAIL'} "
        f"({summary['image_auroc']['mean']:.4f})"
    )
    lines.append(
        f"2. **Mean Recall >= 80.0%**: {'PASS' if rule['recall_pass'] else 'FAIL'} "
        f"({100.0 * summary['recall']['mean']:.1f}%)"
    )
    lines.append(
        f"3. **Mean False Alarm Rate <= 20.0%**: {'PASS' if rule['far_pass'] else 'FAIL'} "
        f"({100.0 * summary['false_alarm_rate']['mean']:.1f}%)"
    )
    lines.append("")
    lines.append(f"**Overall Verdict**: **{'PASS' if rule['passed'] else 'FAIL'}**")
    lines.append("")
    return "\n".join(lines)


def run(
    data_root: Path | str = DEFAULT_DATA_ROOT,
    category: str = CATEGORY,
    out_root: Path | str = DEFAULT_OUT_ROOT,
    results_root: Path | str = DEFAULT_RESULTS_ROOT,
    seeds: Sequence[int] = SEEDS,
    extractor: PatchCoreExtractor | None = None,
) -> dict[str, object]:
    """Run the v3 40-photo learning evaluation across all seeds."""
    data_root = Path(data_root)
    out_root = Path(out_root)
    results_root = Path(results_root)

    json_path = results_root / f"{category}.json"
    csv_path = results_root / f"{category}_scores.csv"
    report_path = results_root / "REPORT_V3.md"

    for p in (json_path, csv_path, report_path):
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite existing result file: {p}")
    for seed in seeds:
        prod_dir = out_root / f"{category}_seed{seed}"
        if prod_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing learned product: {prod_dir}")

    if extractor is None:
        extractor = PatchCoreExtractor(pretrained=True).to("cpu")
    extractor.eval()

    test_samples = list_test_samples(data_root, category)

    seed_results: list[dict[str, object]] = []
    all_csv_rows: list[list[object]] = []

    for seed in seeds:
        picked_paths = pick_photos(data_root, category, seed, n_photos=N_PHOTOS)
        product_name = f"{category}_seed{seed}"
        print(f"[{category}] seed={seed}: learning '{product_name}' from {len(picked_paths)} photos...")

        t_learn0 = time.perf_counter()
        learn_product(
            product_name,
            picked_paths,
            products_root=out_root,
            extractor=extractor,
        )
        learn_time_sec = time.perf_counter() - t_learn0

        loaded = load_learned_product(product_name, products_root=out_root)
        memory_bank = loaded["memory_bank"]
        threshold = float(loaded["threshold"])

        # 5 untimed warm-up checks on learning photos
        for warmup_path in picked_paths[:N_WARMUP]:
            w_tensor = preprocess_photo(warmup_path)
            _ = predict_anomaly(extractor, memory_bank, w_tensor, sigma=4.0, image_size=224)

        labels: list[int] = []
        scores: list[float] = []
        infer_times: list[float] = []
        per_defect_type: dict[str, dict[str, int]] = {}

        for sample in test_samples:
            img_tensor = preprocess_photo(sample.path)
            t0 = time.perf_counter()
            _, score = predict_anomaly(
                extractor,
                memory_bank,
                img_tensor,
                sigma=4.0,
                image_size=224,
            )
            infer_times.append(time.perf_counter() - t0)

            verdict = "DEFECT" if score > threshold else "OK"
            labels.append(sample.label)
            scores.append(score)

            if sample.label == 1:
                dt_stats = per_defect_type.setdefault(
                    sample.defect_type, {"detected": 0, "total": 0}
                )
                dt_stats["total"] += 1
                if verdict == "DEFECT":
                    dt_stats["detected"] += 1

            all_csv_rows.append(
                [
                    seed,
                    str(sample.path),
                    sample.defect_type,
                    sample.label,
                    f"{score:.8f}",
                    f"{threshold:.8f}",
                    verdict,
                ]
            )

        auroc = image_auroc(labels, scores)
        ev = evaluate_threshold(labels, scores, threshold)
        median_infer_sec = float(statistics.median(infer_times))

        print(
            f"[{category}] seed={seed}: AUROC={auroc:.4f}, "
            f"detections={ev['tp']}/{ev['n_defect']} ({100.0 * ev['recall']:.1f}%), "
            f"false_alarms={ev['fp']}/{ev['n_good']} ({100.0 * ev['false_alarm_rate']:.1f}%), "
            f"learn={learn_time_sec:.2f}s, check_median={1000.0 * median_infer_sec:.2f}ms"
        )

        seed_results.append(
            {
                "seed": seed,
                "product_name": product_name,
                "picked_files": [p.name for p in picked_paths],
                "threshold": threshold,
                "image_auroc": auroc,
                "threshold_eval": ev,
                "per_defect_type": per_defect_type,
                "learn_time_sec": learn_time_sec,
                "median_infer_sec": median_infer_sec,
            }
        )

    summary = {
        "image_auroc": _stat_summary([float(r["image_auroc"]) for r in seed_results]),
        "recall": _stat_summary([float(r["threshold_eval"]["recall"]) for r in seed_results]),
        "false_alarm_rate": _stat_summary(
            [float(r["threshold_eval"]["false_alarm_rate"]) for r in seed_results]
        ),
        "learn_time_sec": _stat_summary([float(r["learn_time_sec"]) for r in seed_results]),
        "median_infer_sec": _stat_summary([float(r["median_infer_sec"]) for r in seed_results]),
    }

    rule = evaluate_rule(
        summary["image_auroc"]["mean"],
        summary["recall"]["mean"],
        summary["false_alarm_rate"]["mean"],
    )

    payload: dict[str, object] = {
        "category": category,
        "n_photos": N_PHOTOS,
        "seeds": list(seeds),
        "per_seed": seed_results,
        "summary": summary,
        "rule": rule,
    }

    results_root.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "path", "defect_type", "label", "score", "threshold", "verdict"])
        writer.writerows(all_csv_rows)

    report_md = _build_report_md(category, seed_results, summary, rule)
    report_path.write_text(report_md, encoding="utf-8")

    print(f"Wrote {json_path.as_posix()}, {csv_path.as_posix()}, {report_path.as_posix()}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate 40-photo new product learning (v3).")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--category", default=CATEGORY)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS_ROOT)
    args = parser.parse_args()
    run(
        data_root=args.data_root,
        category=args.category,
        out_root=args.out,
        results_root=args.results,
    )


if __name__ == "__main__":
    main()
