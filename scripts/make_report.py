"""Build results/REPORT.md from saved result files only (no hand-typed numbers)."""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

RESULTS_ROOT = Path("results")
REPORT_PATH = RESULTS_ROOT / "REPORT.md"
HEATMAP_NOTES_PATH = RESULTS_ROOT / "HEATMAP_NOTES.md"

MODELS = ("ae", "patchcore")
MODEL_LABELS = {"ae": "Autoencoder", "patchcore": "PatchCore"}
CATEGORIES = ("bottle", "carpet", "transistor")

MIN_MEAN_AUROC_GAIN = 0.03
MAX_CATEGORY_AUROC_DROP = 0.02
MAX_MEDIAN_INFERENCE_SEC = 1.0
AE_MAX_EPOCHS = 50
WILSON_Z_95 = 1.959963984540054
EXPECTED_VAL_FAR = 0.05


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing result file: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_ae_history(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing AE history file: {path}")
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty AE history file: {path}")
    epochs_run = int(rows[-1]["epoch"])
    if epochs_run < AE_MAX_EPOCHS:
        raise ValueError(
            f"Expected at least {AE_MAX_EPOCHS} epochs in {path}, found {epochs_run}."
        )
    best_row = min(rows, key=lambda r: float(r["val_loss"]))
    return {
        "epochs_run": epochs_run,
        "best_epoch": int(best_row["epoch"]),
        "best_val_loss": float(best_row["val_loss"]),
        "final_val_loss": float(rows[-1]["val_loss"]),
    }


def _wilson_ci(k: int, n: int, z: float = WILSON_Z_95) -> tuple[float, float]:
    if n <= 0:
        raise ValueError(f"n must be positive for Wilson CI, got {n}.")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def build_report() -> str:
    if not HEATMAP_NOTES_PATH.is_file():
        raise FileNotFoundError(f"Missing heatmap notes file: {HEATMAP_NOTES_PATH}")
    heatmap_notes = HEATMAP_NOTES_PATH.read_text(encoding="utf-8").strip()

    data: dict[str, dict[str, dict]] = {m: {} for m in MODELS}
    ae_histories: dict[str, dict[str, object]] = {}

    for model in MODELS:
        for category in CATEGORIES:
            data[model][category] = _load_json(RESULTS_ROOT / model / f"{category}.json")

    for category in CATEGORIES:
        ae_histories[category] = _load_ae_history(RESULTS_ROOT / "ae" / f"{category}_history.csv")

    lines: list[str] = []
    lines.append("# Evaluation Report")
    lines.append("")
    lines.append(
        "Generated from `results/ae/*.json`, `results/ae/*_history.csv`, "
        "`results/patchcore/*.json`, and `results/HEATMAP_NOTES.md`."
    )
    lines.append("")
    lines.append("## Per-Category Results")
    lines.append("")
    lines.append(
        "| Category | Model | Image AUROC | Pixel AUROC | Pixel AP | "
        "FAR @ 95% Recall | Detections (95% Wilson CI) | False Alarms (95% Wilson CI) | "
        "Median Inference (ms) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")

    far_summaries: list[str] = []
    above_expected_far: list[str] = []

    for category in CATEGORIES:
        for model in MODELS:
            m = data[model][category]
            dep = m["deployable_threshold"]
            far95 = m["far_at_95_recall"]

            tp = int(dep["tp"])
            n_def = int(dep["n_defect"])
            fp = int(dep["fp"])
            n_good = int(dep["n_good"])

            recall_pct = 100.0 * float(dep["recall"])
            det_lo, det_hi = _wilson_ci(tp, n_def)

            far_pct = 100.0 * float(dep["false_alarm_rate"])
            fa_lo, fa_hi = _wilson_ci(fp, n_good)

            far95_pct = 100.0 * float(far95["false_alarm_rate"])
            act_rec_pct = 100.0 * float(far95["actual_recall"])
            inf_ms = 1000.0 * float(m["inference_time_sec"]["median"])

            lines.append(
                f"| {category} | {MODEL_LABELS[model]} | "
                f"{m['image_auroc']:.4f} | {m['pixel_auroc']:.4f} | {m['pixel_ap']:.4f} | "
                f"{far95_pct:.1f}% (rec {act_rec_pct:.1f}%) | "
                f"{tp}/{n_def} ({recall_pct:.1f}%, [{100.0 * det_lo:.1f}%, {100.0 * det_hi:.1f}%]) | "
                f"{fp}/{n_good} ({far_pct:.1f}%, [{100.0 * fa_lo:.1f}%, {100.0 * fa_hi:.1f}%]) | "
                f"{inf_ms:.2f} |"
            )

            label = f"{MODEL_LABELS[model]}/{category}"
            far_summaries.append(
                f"{label}: {far_pct:.1f}% [{100.0 * fa_lo:.1f}%, {100.0 * fa_hi:.1f}%]"
            )
            if fa_lo > EXPECTED_VAL_FAR:
                above_expected_far.append(
                    f"{label} ({far_pct:.1f}%, 95% CI [{100.0 * fa_lo:.1f}%, {100.0 * fa_hi:.1f}%])"
                )

    lines.append("")
    lines.append(
        "FAR @ 95% Recall is descriptive only: its threshold is chosen "
        "using test labels. The deployable threshold uses validation images only."
    )
    lines.append("")
    lines.append("## Model Averages Across Categories")
    lines.append("")
    lines.append("| Model | Mean Image AUROC | Mean Pixel AUROC | Mean Pixel AP | Max Median Inference (s) |")
    lines.append("|---|---:|---:|---:|---:|")

    mean_img_auroc: dict[str, float] = {}
    max_inf_sec: dict[str, float] = {}
    for model in MODELS:
        img_aurocs = [float(data[model][c]["image_auroc"]) for c in CATEGORIES]
        pix_aurocs = [float(data[model][c]["pixel_auroc"]) for c in CATEGORIES]
        pix_aps = [float(data[model][c]["pixel_ap"]) for c in CATEGORIES]
        inf_secs = [float(data[model][c]["inference_time_sec"]["median"]) for c in CATEGORIES]

        mean_img_auroc[model] = statistics.mean(img_aurocs)
        max_inf_sec[model] = max(inf_secs)

        lines.append(
            f"| {MODEL_LABELS[model]} | {mean_img_auroc[model]:.4f} | "
            f"{statistics.mean(pix_aurocs):.4f} | {statistics.mean(pix_aps):.4f} | "
            f"{max_inf_sec[model]:.4f} |"
        )

    # Success rule evaluation from EVALUATION_PLAN.md
    mean_diff = mean_img_auroc["patchcore"] - mean_img_auroc["ae"]
    rule1_pass = mean_diff >= MIN_MEAN_AUROC_GAIN

    cat_diffs = {
        c: float(data["patchcore"][c]["image_auroc"]) - float(data["ae"][c]["image_auroc"])
        for c in CATEGORIES
    }
    min_cat_diff = min(cat_diffs.values())
    rule2_pass = min_cat_diff >= -MAX_CATEGORY_AUROC_DROP

    rule3_pass = max_inf_sec["patchcore"] < MAX_MEDIAN_INFERENCE_SEC
    overall_win = rule1_pass and rule2_pass and rule3_pass

    lines.append("")
    lines.append("## Success Rule Verdict (`EVALUATION_PLAN.md`)")
    lines.append("")
    lines.append(
        f"1. **Mean image AUROC >= +{MIN_MEAN_AUROC_GAIN:.2f} above Autoencoder**: "
        f"{'PASS' if rule1_pass else 'FAIL'} "
        f"(PatchCore {mean_img_auroc['patchcore']:.4f} vs Autoencoder {mean_img_auroc['ae']:.4f}, "
        f"diff = {mean_diff:+.4f})"
    )
    diff_details = ", ".join(f"{c}: {cat_diffs[c]:+.4f}" for c in CATEGORIES)
    lines.append(
        f"2. **No category > {MAX_CATEGORY_AUROC_DROP:.2f} below Autoencoder**: "
        f"{'PASS' if rule2_pass else 'FAIL'} ({diff_details})"
    )
    time_details = ", ".join(
        f"{c}: {float(data['patchcore'][c]['inference_time_sec']['median']):.4f}s"
        for c in CATEGORIES
    )
    lines.append(
        f"3. **Median CPU inference time < {MAX_MEDIAN_INFERENCE_SEC:.1f}s in every category**: "
        f"{'PASS' if rule3_pass else 'FAIL'} ({time_details})"
    )
    lines.append("")
    lines.append(
        f"**Verdict**: **{'PatchCore WINS' if overall_win else 'PatchCore DOES NOT WIN'}** "
        f"({'all 3 criteria satisfied' if overall_win else 'one or more criteria failed'})."
    )

    lines.append("")
    lines.append("## Heatmap review")
    lines.append("")
    lines.append(heatmap_notes)

    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    capped_cats = [
        f"{c} (epochs={ae_histories[c]['epochs_run']}, best_epoch={ae_histories[c]['best_epoch']}, "
        f"best_val_loss={ae_histories[c]['best_val_loss']:.6f})"
        for c in CATEGORIES
        if int(ae_histories[c]["epochs_run"]) == AE_MAX_EPOCHS
    ]
    if capped_cats:
        lines.append(
            f"- **Autoencoder {AE_MAX_EPOCHS}-epoch cap**: Training reached the {AE_MAX_EPOCHS}-epoch limit "
            f"without triggering early stopping ({'; '.join(capped_cats)}), so those models may still be under-trained."
        )
    lines.append(
        "- **Simplified PatchCore**: Uses frozen ImageNet ResNet-18 (`layer2` + `layer3`) with a 10% greedy coreset "
        "and no neighborhood score reweighting, differing from the full PatchCore paper."
    )
    sample_counts = ", ".join(
        f"{c}: {int(data['patchcore'][c]['deployable_threshold']['n_good'])} good / "
        f"{int(data['patchcore'][c]['deployable_threshold']['n_defect'])} defect"
        for c in CATEGORIES
    )
    lines.append(
        f"- **Small test-set sample counts**: ({sample_counts}); each individual image shifts rates noticeably."
    )
    above_text = (
        "; ".join(above_expected_far)
        if above_expected_far
        else "none"
    )
    lines.append(
        f"- **Validation-only deployable threshold vs. observed false-alarm rates**: Set at the 95th percentile "
        f"of `val_scores` (expected ~{100.0 * EXPECTED_VAL_FAR:.0f}% false-alarm rate on in-distribution good samples, "
        f"without test-set tuning). Observed test false-alarm rates (95% Wilson CI): {'; '.join(far_summaries)}. "
        f"Models/categories whose 95% Wilson interval lies fully above {100.0 * EXPECTED_VAL_FAR:.0f}%: {above_text}."
    )
    lines.append("")

    return "\n".join(lines)


def main() -> None:
    report = build_report()
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(f"Wrote {REPORT_PATH.as_posix()}")


if __name__ == "__main__":
    main()
