"""Run the v5 final evaluation on capsule and metal_nut (current vs C_mild)."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from defect.patchcore import PatchCoreExtractor
from defect.robust import (
    COPY_SETS,
    TEST_CHANGES,
    apply_change,
    extract_patches,
    learn_bank,
    load_resized,
    score_patches,
    threshold_from,
    to_input,
)
from scripts.practice_v5 import (
    CHANGED_CONDITIONS,
    _evaluate_condition,
    _load_product_splits,
)

PRODUCTS = ("capsule", "metal_nut")
SIZES = (5, 10, 20, 40)
SEEDS = (42, 43, 44, 45, 46)
VERSIONS = ("current", "new")
RULE_SIZE = 20
COPY_SET = "mild"
CANDIDATE_COUNTS = (10, 20, 40)
TOL = 1e-9


def _stat_mm(values: Sequence[float]) -> dict[str, float]:
    return {
        "mean": float(statistics.mean(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _summarize_product_version_size(seed_entries: Sequence[dict[str, object]]) -> dict[str, object]:
    unch_auroc = [float(e["conditions"]["none"]["image_auroc"]) for e in seed_entries]
    unch_recall = [float(e["conditions"]["none"]["recall"]) for e in seed_entries]
    unch_far = [float(e["conditions"]["none"]["false_alarm_rate"]) for e in seed_entries]
    unch_test_only_far = [
        float(e["conditions"]["none"]["test_only_false_alarms"]["rate"]) for e in seed_entries
    ]

    chg_auroc = [
        statistics.mean(float(e["conditions"][c]["image_auroc"]) for c in CHANGED_CONDITIONS)
        for e in seed_entries
    ]
    chg_recall = [
        statistics.mean(float(e["conditions"][c]["recall"]) for c in CHANGED_CONDITIONS)
        for e in seed_entries
    ]
    chg_far = [
        statistics.mean(float(e["conditions"][c]["false_alarm_rate"]) for c in CHANGED_CONDITIONS)
        for e in seed_entries
    ]
    learn_secs = [float(e["learn_seconds"]) for e in seed_entries]

    far_by_change = {
        c: float(statistics.mean(float(e["conditions"][c]["false_alarm_rate"]) for e in seed_entries))
        for c in CHANGED_CONDITIONS
    }

    return {
        "unchanged_auroc": _stat_mm(unch_auroc),
        "unchanged_recall": _stat_mm(unch_recall),
        "unchanged_far": _stat_mm(unch_far),
        "unchanged_test_only_far": float(statistics.mean(unch_test_only_far)),
        "changed_auroc": _stat_mm(chg_auroc),
        "changed_recall": _stat_mm(chg_recall),
        "changed_far": _stat_mm(chg_far),
        "far_by_change": far_by_change,
        "learn_seconds": _stat_mm(learn_secs),
    }


def _get_size_entry(version_map: dict, size: int) -> dict:
    if size in version_map:
        return version_map[size]
    return version_map[str(size)]


def evaluate_rule(summary: dict) -> dict[str, object]:
    """Evaluate the 4-part v5 success rule on unrounded size 20 means."""
    cap_cur = _get_size_entry(summary["capsule"]["current"], RULE_SIZE)
    cap_new = _get_size_entry(summary["capsule"]["new"], RULE_SIZE)
    nut_cur = _get_size_entry(summary["metal_nut"]["current"], RULE_SIZE)
    nut_new = _get_size_entry(summary["metal_nut"]["new"], RULE_SIZE)

    cap_cur_chg_far = float(cap_cur["changed_far"]["mean"])
    cap_new_chg_far = float(cap_new["changed_far"]["mean"])
    cap_far_gain = cap_cur_chg_far - cap_new_chg_far
    part1 = (cap_new_chg_far <= 0.20 + TOL) and (cap_far_gain >= 0.10 - TOL)

    nut_cur_chg_far = float(nut_cur["changed_far"]["mean"])
    nut_new_chg_far = float(nut_new["changed_far"]["mean"])
    nut_far_delta = nut_new_chg_far - nut_cur_chg_far
    part2 = (nut_new_chg_far <= 0.20 + TOL) and (nut_far_delta <= 0.02 + TOL)

    cap_rec_drop = float(cap_cur["unchanged_recall"]["mean"]) - float(cap_new["unchanged_recall"]["mean"])
    nut_rec_drop = float(nut_cur["unchanged_recall"]["mean"]) - float(nut_new["unchanged_recall"]["mean"])
    mean_rec_drop = 0.5 * (cap_rec_drop + nut_rec_drop)
    part3 = (
        (mean_rec_drop <= 0.05 + TOL)
        and (cap_rec_drop <= 0.10 + TOL)
        and (nut_rec_drop <= 0.10 + TOL)
    )

    cap_auc_drop = float(cap_cur["unchanged_auroc"]["mean"]) - float(cap_new["unchanged_auroc"]["mean"])
    nut_auc_drop = float(nut_cur["unchanged_auroc"]["mean"]) - float(nut_new["unchanged_auroc"]["mean"])
    mean_auc_drop = 0.5 * (cap_auc_drop + nut_auc_drop)
    part4 = mean_auc_drop <= 0.01 + TOL

    passed = part1 and part2 and part3 and part4
    capsule_no_fix_needed = cap_cur_chg_far < 0.10

    return {
        "part1": part1,
        "part2": part2,
        "part3": part3,
        "part4": part4,
        "passed": passed,
        "capsule_no_fix_needed": capsule_no_fix_needed,
        "numbers": {
            "capsule_current_changed_far": cap_cur_chg_far,
            "capsule_new_changed_far": cap_new_chg_far,
            "capsule_changed_far_gain": cap_far_gain,
            "metal_nut_current_changed_far": nut_cur_chg_far,
            "metal_nut_new_changed_far": nut_new_chg_far,
            "metal_nut_changed_far_delta": nut_far_delta,
            "capsule_recall_drop": cap_rec_drop,
            "metal_nut_recall_drop": nut_rec_drop,
            "mean_recall_drop": mean_rec_drop,
            "capsule_auroc_drop": cap_auc_drop,
            "metal_nut_auroc_drop": nut_auc_drop,
            "mean_auroc_drop": mean_auc_drop,
        },
    }


def smallest_photo_count(summary: dict, version: str) -> int | None:
    """Return smallest count in (10, 20, 40) where it and all larger counts pass for both products."""
    passing: dict[int, bool] = {}
    for sz in CANDIDATE_COUNTS:
        ok = True
        for product in PRODUCTS:
            s = _get_size_entry(summary[product][version], sz)
            if (
                float(s["unchanged_auroc"]["mean"]) < 0.90 - TOL
                or float(s["unchanged_recall"]["mean"]) < 0.80 - TOL
                or float(s["unchanged_far"]["mean"]) > 0.20 + TOL
            ):
                ok = False
                break
        passing[sz] = ok

    for idx, sz in enumerate(CANDIDATE_COUNTS):
        if all(passing[larger] for larger in CANDIDATE_COUNTS[idx:]):
            return sz
    return None


def _fmt_mm(stat: dict[str, float], pct: bool = False) -> str:
    if pct:
        return f"{100.0 * stat['mean']:.1f}% ({100.0 * stat['min']:.1f}% to {100.0 * stat['max']:.1f}%)"
    return f"{stat['mean']:.4f} ({stat['min']:.4f} to {stat['max']:.4f})"


def build_report(
    summary: dict,
    rule: dict[str, object],
    payloads: dict[str, dict[str, object]] | None = None,
) -> str:
    """Build REPORT_V5.md from summary, rule result, and optional per-seed payloads."""
    nums = rule["numbers"]
    lines: list[str] = []
    lines.append("# Evaluation Report v5: Changed Conditions and Fewer Photos")
    lines.append("")
    lines.append("## Verdict (`EVALUATION_PLAN_V5.md`)")
    lines.append("")
    lines.append(
        f"1. **Capsule changed FAR <= 20% and >= 10 pts lower**: "
        f"{'PASS' if rule['part1'] else 'FAIL'} "
        f"(current={100.0 * nums['capsule_current_changed_far']:.1f}%, "
        f"new={100.0 * nums['capsule_new_changed_far']:.1f}%, "
        f"gain={100.0 * nums['capsule_changed_far_gain']:+.1f} pts)"
    )
    lines.append(
        f"2. **Metal nut changed FAR <= 20% and <= +2 pts vs current**: "
        f"{'PASS' if rule['part2'] else 'FAIL'} "
        f"(current={100.0 * nums['metal_nut_current_changed_far']:.1f}%, "
        f"new={100.0 * nums['metal_nut_new_changed_far']:.1f}%, "
        f"delta={100.0 * nums['metal_nut_changed_far_delta']:+.1f} pts)"
    )
    lines.append(
        f"3. **Unchanged detection drop <= 5 pts mean and <= 10 pts each**: "
        f"{'PASS' if rule['part3'] else 'FAIL'} "
        f"(mean drop={100.0 * nums['mean_recall_drop']:+.1f} pts; "
        f"capsule={100.0 * nums['capsule_recall_drop']:+.1f} pts, "
        f"metal_nut={100.0 * nums['metal_nut_recall_drop']:+.1f} pts)"
    )
    lines.append(
        f"4. **Unchanged AUROC drop <= 0.01 mean**: "
        f"{'PASS' if rule['part4'] else 'FAIL'} "
        f"(mean drop={nums['mean_auroc_drop']:+.4f}; "
        f"capsule={nums['capsule_auroc_drop']:+.4f}, "
        f"metal_nut={nums['metal_nut_auroc_drop']:+.4f})"
    )
    lines.append("")
    lines.append(f"**Overall Verdict**: **{'PASS' if rule['passed'] else 'FAIL'}**")
    if rule["capsule_no_fix_needed"]:
        lines.append("")
        lines.append("No fix was needed on capsule")

    lines.append("")
    lines.append("## Smallest Passing Photo Count (10, 20, 40)")
    lines.append("")
    for v in VERSIONS:
        cnt = smallest_photo_count(summary, v)
        lines.append(f"- **{v}**: {cnt if cnt is not None else 'no count passed'}")

    for product in PRODUCTS:
        lines.append("")
        lines.append(f"## Product: `{product}` (Sizes x Versions)")
        lines.append("")
        lines.append(
            "| Size | Version | Unch AUROC | Unch Detection | Unch FAR | "
            "Chg FAR | Chg Detection | Learn (s) |"
        )
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|")
        for sz in SIZES:
            for v in VERSIONS:
                s = _get_size_entry(summary[product][v], sz)
                lines.append(
                    f"| {sz} | {v} | {_fmt_mm(s['unchanged_auroc'])} | "
                    f"{_fmt_mm(s['unchanged_recall'], pct=True)} | "
                    f"{_fmt_mm(s['unchanged_far'], pct=True)} | "
                    f"{_fmt_mm(s['changed_far'], pct=True)} | "
                    f"{_fmt_mm(s['changed_recall'], pct=True)} | "
                    f"{s['learn_seconds']['mean']:.2f} ({s['learn_seconds']['min']:.2f} to {s['learn_seconds']['max']:.2f}) |"
                )

        lines.append("")
        lines.append(f"### `{product}` at Size {RULE_SIZE}: False Alarms by Change & `test/good` Only")
        lines.append("")
        lines.append(
            "| Version | `test/good` Only Unch FAR | "
            + " | ".join(f"FAR {c}" for c in CHANGED_CONDITIONS)
            + " |"
        )
        lines.append("|---|---:|" + "|".join("---:" for _ in CHANGED_CONDITIONS) + "|")
        for v in VERSIONS:
            s = _get_size_entry(summary[product][v], RULE_SIZE)
            chg_cells = " | ".join(f"{100.0 * s['far_by_change'][c]:.1f}%" for c in CHANGED_CONDITIONS)
            lines.append(f"| {v} | {100.0 * s['unchanged_test_only_far']:.1f}% | {chg_cells} |")

        if payloads and product in payloads:
            ver_data = payloads[product]["versions"]
            lines.append("")
            lines.append(f"### `{product}` at Size {RULE_SIZE}: Unchanged Detections by Defect Type (Summed Over 5 Seeds)")
            lines.append("")
            first_entries = _get_size_entry(ver_data["current"], RULE_SIZE)
            defect_types = sorted(first_entries[0]["conditions"]["none"]["detections_by_defect_type"].keys())
            lines.append("| Version | " + " | ".join(defect_types) + " |")
            lines.append("|---|" + "|".join("---:" for _ in defect_types) + "|")
            for v in VERSIONS:
                entries = _get_size_entry(ver_data[v], RULE_SIZE)
                cells = []
                for dt in defect_types:
                    det = sum(e["conditions"]["none"]["detections_by_defect_type"][dt]["detected"] for e in entries)
                    tot = sum(e["conditions"]["none"]["detections_by_defect_type"][dt]["total"] for e in entries)
                    cells.append(f"{det}/{tot}")
                lines.append(f"| {v} | " + " | ".join(cells) + " |")

            lines.append("")
            lines.append(f"### `{product}` at Size {RULE_SIZE}: Per-Seed Details")
            lines.append("")
            lines.append("| Version | Seed | Threshold | Unch AUROC | Unch Detection | Unch FAR | Chg FAR |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for v in VERSIONS:
                for e in _get_size_entry(ver_data[v], RULE_SIZE):
                    none_c = e["conditions"]["none"]
                    chg_f = statistics.mean(float(e["conditions"][c]["false_alarm_rate"]) for c in CHANGED_CONDITIONS)
                    lines.append(
                        f"| {v} | {e['seed']} | {e['threshold']:.6f} | "
                        f"{none_c['image_auroc']:.4f} | "
                        f"{none_c['tp']}/{none_c['tp'] + none_c['fn']} ({100.0 * none_c['recall']:.1f}%) | "
                        f"{none_c['fp']}/{none_c['fp'] + none_c['tn']} ({100.0 * none_c['false_alarm_rate']:.1f}%) | "
                        f"{100.0 * chg_f:.1f}% |"
                    )

    lines.append("")
    lines.append("Note: The image changes in this test are made by software and are not the same as real changes in light, focus, or camera position.")
    lines.append("")
    return "\n".join(lines)


def run(
    products: Sequence[str] = PRODUCTS,
    sizes: Sequence[int] = SIZES,
    seeds: Sequence[int] = SEEDS,
    results_root: Path | str = Path("results/v5"),
    out_root: Path | str = Path("outputs/v5"),
    extractor: PatchCoreExtractor | None = None,
) -> dict[str, object]:
    """Run the v5 final evaluation."""
    results_root = Path(results_root)
    out_root = Path(out_root)
    max_size = max(sizes)
    write_report = set(products) == set(PRODUCTS) and set(sizes) == {5, 10, 20, 40}

    # Refuse to overwrite any existing output file before starting
    for p in products:
        for existing in (out_root / f"{p}_scores.csv", results_root / f"{p}.json"):
            if existing.exists():
                raise FileExistsError(f"Refusing to overwrite existing file: {existing}")
    if write_report and (results_root / "REPORT_V5.md").exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {results_root / 'REPORT_V5.md'}")

    # Load all product splits up front so missing data fails immediately
    splits_by_product = {p: _load_product_splits(p, max_size=max_size) for p in products}

    if extractor is None:
        extractor = PatchCoreExtractor(pretrained=True).to("cpu")
    extractor.eval()

    out_root.mkdir(parents=True, exist_ok=True)
    results_root.mkdir(parents=True, exist_ok=True)

    payloads: dict[str, dict[str, object]] = {}
    summary: dict[str, dict[str, dict[int, dict[str, object]]]] = {}

    for product in products:
        pool, extra_paths, test_items = splits_by_product[product]
        print(f"[{product}] extracting test patches for {len(test_items)} images x {len(TEST_CHANGES)} conditions...")
        test_patches: dict[str, list] = {c.name: [] for c in TEST_CHANGES}
        for it in test_items:
            img256 = load_resized(it.path)
            for cond in TEST_CHANGES:
                test_patches[cond.name].append(
                    extract_patches(extractor, to_input(apply_change(img256, cond)))
                )

        csv_rows: list[list[object]] = []
        picked_files: dict[str, list[str]] = {}
        versions_payload: dict[str, dict[str, list[dict[str, object]]]] = {
            v: {str(sz): [] for sz in sizes} for v in VERSIONS
        }

        for seed in seeds:
            picked = random.Random(seed).sample(pool, max_size)
            picked_files[str(seed)] = [p.name for p in picked]

            for sz in sizes:
                images256 = [load_resized(p) for p in picked[:sz]]

                t0 = time.perf_counter()
                res_cur = learn_bank(images256, extractor)
                thr_cur = threshold_from(res_cur)
                print(f"[{product}] seed={seed} size={sz} version=current learned in {time.perf_counter() - t0:.2f}s")

                t0 = time.perf_counter()
                res_new = learn_bank(
                    images256,
                    extractor,
                    bank_copies=COPY_SETS[COPY_SET],
                    score_copies={COPY_SET: COPY_SETS[COPY_SET]},
                )
                thr_new = threshold_from(res_new, COPY_SET)
                print(f"[{product}] seed={seed} size={sz} version=new learned in {time.perf_counter() - t0:.2f}s")

                for v, res_obj, thr in (("current", res_cur, thr_cur), ("new", res_new, thr_new)):
                    cond_metrics: dict[str, dict[str, object]] = {}
                    for cond in TEST_CHANGES:
                        cond_scores = [
                            score_patches(patches, res_obj.bank) for patches in test_patches[cond.name]
                        ]
                        cond_metrics[cond.name] = _evaluate_condition(test_items, cond_scores, thr)
                        for it, sc in zip(test_items, cond_scores):
                            verdict = "DEFECT" if sc > thr else "OK"
                            csv_rows.append(
                                [
                                    seed,
                                    sz,
                                    v,
                                    cond.name,
                                    it.path.name,
                                    it.source,
                                    it.defect_type,
                                    it.label,
                                    f"{sc:.8f}",
                                    f"{thr:.8f}",
                                    verdict,
                                ]
                            )

                    versions_payload[v][str(sz)].append(
                        {
                            "seed": seed,
                            "threshold": thr,
                            "bank_seconds": res_obj.bank_seconds,
                            "scoring_seconds": res_obj.scoring_seconds,
                            "learn_seconds": res_obj.bank_seconds + res_obj.scoring_seconds,
                            "conditions": cond_metrics,
                        }
                    )

        del test_patches

        prod_summary: dict[str, dict[int, dict[str, object]]] = {v: {} for v in VERSIONS}
        for v in VERSIONS:
            for sz in sizes:
                prod_summary[v][sz] = _summarize_product_version_size(versions_payload[v][str(sz)])
        summary[product] = prod_summary

        csv_path = out_root / f"{product}_scores.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "seed",
                    "size",
                    "version",
                    "condition",
                    "file",
                    "source",
                    "defect_type",
                    "label",
                    "score",
                    "threshold",
                    "verdict",
                ]
            )
            writer.writerows(csv_rows)

        payload: dict[str, object] = {
            "product": product,
            "settings": {
                "sizes": list(sizes),
                "seeds": list(seeds),
                "versions": list(VERSIONS),
                "copy_set": COPY_SET,
                "copy_changes": [asdict(c) for c in COPY_SETS[COPY_SET]],
                "test_changes": [asdict(c) for c in TEST_CHANGES],
            },
            "picked_files": picked_files,
            "extra_files": [p.name for p in extra_paths],
            "versions": versions_payload,
            "summary": {
                v: {str(sz): prod_summary[v][sz] for sz in sizes} for v in VERSIONS
            },
        }
        (results_root / f"{product}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        payloads[product] = payload

    result_obj: dict[str, object] = {"payloads": payloads, "summary": summary}
    if write_report:
        rule = evaluate_rule(summary)
        report_md = build_report(summary, rule, payloads=payloads)
        (results_root / "REPORT_V5.md").write_text(report_md, encoding="utf-8")
        result_obj["rule"] = rule

    return result_obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v5 final evaluation on capsule and metal_nut.")
    parser.add_argument("--results", type=Path, default=Path("results/v5"))
    parser.add_argument("--out", type=Path, default=Path("outputs/v5"))
    args = parser.parse_args()
    run(results_root=args.results, out_root=args.out)


if __name__ == "__main__":
    main()
