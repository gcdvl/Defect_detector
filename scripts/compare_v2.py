"""Compare PatchCore input224 vs input336 from saved outputs and write REPORT_V2.md."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

CONFIRMATORY = ("screw", "grid")
EXPLORATORY = ("bottle", "carpet", "transistor")
ALL_CATEGORIES = CONFIRMATORY + EXPLORATORY

V1_OUTPUTS = Path("outputs/patchcore")
V1_RESULTS = Path("results/patchcore")
V2_OUTPUTS = Path("outputs/patchcore_v2")
V2_RESULTS = Path("results/patchcore_v2")
REPORT_PATH = V2_RESULTS / "REPORT_V2.md"

N_BOOT = 10_000
BOOT_SEED = 42
MIN_MEAN_GAIN = 0.01
MAX_CAT_DROP = 0.01
MAX_MEDIAN_SEC = 1.0


def _load_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing results JSON: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_scores(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing scores.csv: {path}")
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify_same_order(rows_a: list[dict[str, str]], rows_b: list[dict[str, str]], category: str) -> None:
    """Verify both score files have identical images in identical order."""
    if len(rows_a) != len(rows_b):
        raise ValueError(
            f"[{category}] Row count mismatch: 224={len(rows_a)} != 336={len(rows_b)}"
        )
    for i, (ra, rb) in enumerate(zip(rows_a, rows_b)):
        if (
            Path(ra["path"]) != Path(rb["path"])
            or int(ra["label"]) != int(rb["label"])
            or ra["defect_type"] != rb["defect_type"]
        ):
            raise ValueError(
                f"[{category}] Image order mismatch at index {i}: "
                f"224=({ra['path']}, {ra['label']}, {ra['defect_type']}) != "
                f"336=({rb['path']}, {rb['label']}, {rb['defect_type']})"
            )


def paired_bootstrap_auroc_diff(
    labels: np.ndarray,
    scores_224: np.ndarray,
    scores_336: np.ndarray,
    n_resamples: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> tuple[float, float, float]:
    """Compute observed (336 - 224) image AUROC diff and 95% stratified paired bootstrap CI."""
    good_idx = np.where(labels == 0)[0]
    defect_idx = np.where(labels == 1)[0]
    if len(good_idx) == 0 or len(defect_idx) == 0:
        raise ValueError("Both good and defect samples are required for bootstrap AUROC diff.")

    obs_diff = float(roc_auc_score(labels, scores_336) - roc_auc_score(labels, scores_224))
    rng = np.random.default_rng(seed)

    diffs = np.empty(n_resamples, dtype=np.float64)
    n_good = len(good_idx)
    n_def = len(defect_idx)

    for b in range(n_resamples):
        g_sample = rng.choice(good_idx, size=n_good, replace=True)
        d_sample = rng.choice(defect_idx, size=n_def, replace=True)
        idx = np.concatenate([g_sample, d_sample])
        y_b = labels[idx]
        diffs[b] = roc_auc_score(y_b, scores_336[idx]) - roc_auc_score(y_b, scores_224[idx])

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    return obs_diff, float(ci_low), float(ci_high)


def _paths_for(category: str) -> tuple[tuple[Path, Path], tuple[Path, Path]]:
    if category in CONFIRMATORY:
        p224 = (V2_OUTPUTS / "input224" / category / "scores.csv", V2_RESULTS / "input224" / f"{category}.json")
    else:
        p224 = (V1_OUTPUTS / category / "scores.csv", V1_RESULTS / f"{category}.json")
    p336 = (V2_OUTPUTS / "input336" / category / "scores.csv", V2_RESULTS / "input336" / f"{category}.json")
    return p224, p336


def _check_result_sizes(res: dict, expected_resize: int, expected_crop: int, path: Path) -> None:
    """Verify saved metrics JSON matches expected resize/crop (v1 files without them count as 256/224)."""
    actual_resize = int(res.get("resize", 256))
    actual_crop = int(res.get("crop", 224))
    if (actual_resize, actual_crop) != (expected_resize, expected_crop):
        raise ValueError(
            f"Size mismatch in {path}: expected {expected_resize}/{expected_crop}, "
            f"got {actual_resize}/{actual_crop}."
        )


def build_report() -> str:
    records: dict[str, dict[str, object]] = {}

    for category in ALL_CATEGORIES:
        (s224_path, r224_path), (s336_path, r336_path) = _paths_for(category)
        rows_224 = _load_scores(s224_path)
        rows_336 = _load_scores(s336_path)
        verify_same_order(rows_224, rows_336, category)

        res_224 = _load_json(r224_path)
        res_336 = _load_json(r336_path)
        _check_result_sizes(res_224, 256, 224, r224_path)
        _check_result_sizes(res_336, 384, 336, r336_path)

        labels = np.array([int(r["label"]) for r in rows_224], dtype=np.int64)
        scores_224 = np.array([float(r["score"]) for r in rows_224], dtype=np.float64)
        scores_336 = np.array([float(r["score"]) for r in rows_336], dtype=np.float64)

        diff_obs, ci_lo, ci_hi = paired_bootstrap_auroc_diff(labels, scores_224, scores_336)
        json_diff = float(res_336["image_auroc"]) - float(res_224["image_auroc"])
        if abs(diff_obs - json_diff) > 1e-4:
            raise ValueError(f"[{category}] results JSON does not match scores.csv")

        carpet_missed_status = None
        if category == "carpet":
            thr_336 = float(res_336["deployable_threshold"]["threshold"])
            target_row = next(
                (
                    r
                    for r in rows_336
                    if r["defect_type"] == "metal_contamination"
                    and Path(r["path"]).name == "000.png"
                ),
                None,
            )
            if target_row is None:
                raise FileNotFoundError("Missing carpet metal_contamination/000.png in 336 scores.csv")
            sc = float(target_row["score"])
            carpet_missed_status = {
                "score": sc,
                "threshold": thr_336,
                "detected": sc > thr_336,
            }

        records[category] = {
            "res_224": res_224,
            "res_336": res_336,
            "diff_obs": diff_obs,
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "carpet_missed_status": carpet_missed_status,
        }

    # Win rule on confirmatory categories (screw, grid)
    mean_224 = statistics.mean(float(records[c]["res_224"]["image_auroc"]) for c in CONFIRMATORY)
    mean_336 = statistics.mean(float(records[c]["res_336"]["image_auroc"]) for c in CONFIRMATORY)
    mean_gain = mean_336 - mean_224
    rule1 = mean_gain >= MIN_MEAN_GAIN

    cat_diffs = {
        c: float(records[c]["res_336"]["image_auroc"]) - float(records[c]["res_224"]["image_auroc"])
        for c in CONFIRMATORY
    }
    rule2 = min(cat_diffs.values()) >= -MAX_CAT_DROP

    times_336 = {
        c: float(records[c]["res_336"]["inference_time_sec"]["median"])
        for c in CONFIRMATORY
    }
    rule3 = max(times_336.values()) < MAX_MEDIAN_SEC
    v2_wins = rule1 and rule2 and rule3

    uncertain_cats = [
        c for c in CONFIRMATORY if float(records[c]["ci_lo"]) <= 0.0 <= float(records[c]["ci_hi"])
    ]

    lines: list[str] = []
    lines.append("# PatchCore v2 Evaluation Report (`input224` vs `input336`)")
    lines.append("")
    lines.append("## Results by Category")
    lines.append("")
    lines.append(
        "| Split | Category | Input | Image AUROC | AUROC Diff (336-224, 95% Boot CI) | "
        "Pixel AUROC | Pixel AP | Recall | False Alarms | FAR @ 95% Recall | Median Inference (ms) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for split_name, cats in (("Confirmatory", CONFIRMATORY), ("Exploratory", EXPLORATORY)):
        for c in cats:
            rec = records[c]
            diff_str = f"{rec['diff_obs']:+.4f} [{rec['ci_lo']:+.4f}, {rec['ci_hi']:+.4f}]"
            for inp, res in (("224", rec["res_224"]), ("336", rec["res_336"])):
                dep = res["deployable_threshold"]
                cell_diff = diff_str if inp == "336" else "-"
                lines.append(
                    f"| {split_name} | {c} | {inp} | "
                    f"{float(res['image_auroc']):.4f} | {cell_diff} | "
                    f"{float(res['pixel_auroc']):.4f} | {float(res['pixel_ap']):.4f} | "
                    f"{int(dep['tp'])}/{int(dep['n_defect'])} ({100.0 * float(dep['recall']):.1f}%) | "
                    f"{int(dep['fp'])}/{int(dep['n_good'])} ({100.0 * float(dep['false_alarm_rate']):.1f}%) | "
                    f"{100.0 * float(res['far_at_95_recall']['false_alarm_rate']):.1f}% | "
                    f"{1000.0 * float(res['inference_time_sec']['median']):.2f} |"
                )

    lines.append("")
    lines.append("## Confirmatory Win Rule Verdict (`screw` and `grid`)")
    lines.append("")
    lines.append(
        f"1. **Mean image AUROC >= +{MIN_MEAN_GAIN:.2f} above v1**: "
        f"{'PASS' if rule1 else 'FAIL'} (336={mean_336:.4f} vs 224={mean_224:.4f}, diff={mean_gain:+.4f})"
    )
    lines.append(
        f"2. **Neither category > {MAX_CAT_DROP:.2f} below v1**: "
        f"{'PASS' if rule2 else 'FAIL'} "
        f"(screw={cat_diffs['screw']:+.4f}, grid={cat_diffs['grid']:+.4f})"
    )
    lines.append(
        f"3. **Median CPU inference time < {MAX_MEDIAN_SEC:.1f}s in each**: "
        f"{'PASS' if rule3 else 'FAIL'} "
        f"(screw={times_336['screw']:.4f}s, grid={times_336['grid']:.4f}s)"
    )
    lines.append("")
    verdict_line = f"**Verdict**: **{'v2 WINS' if v2_wins else 'v2 DOES NOT WIN'}**."
    if uncertain_cats:
        verdict_line += (
            f" Note: the 95% bootstrap interval includes 0 for {', '.join(uncertain_cats)}, "
            "so the difference is uncertain."
        )
    lines.append(verdict_line)

    carpet_status = records["carpet"]["carpet_missed_status"]
    if carpet_status is not None:
        lines.append("")
        lines.append("## Exploratory Check: `carpet` `metal_contamination/000.png`")
        lines.append("")
        lines.append(
            f"- Detected under v2 (`input336`): **{'YES' if carpet_status['detected'] else 'NO'}** "
            f"(score={carpet_status['score']:.6f}, threshold={carpet_status['threshold']:.6f})."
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
