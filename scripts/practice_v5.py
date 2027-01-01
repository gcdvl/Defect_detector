"""Run the v5 practice robustness experiment across biscuit, screw, transistor, and hazelnut."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from defect.data import IMAGE_EXTENSIONS, list_test_samples, list_train_samples
from defect.metrics import evaluate_threshold, image_auroc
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

ALLOWED_PRODUCTS = ("biscuit", "screw", "transistor", "hazelnut")
VERSION_ORDER = ("A", "D_mild", "D_wide", "B_mild", "B_wide", "C_mild", "C_wide")
VERSION_BANK = {
    "A": "none",
    "D_mild": "none",
    "D_wide": "none",
    "B_mild": "mild",
    "B_wide": "wide",
    "C_mild": "mild",
    "C_wide": "wide",
}
VERSION_SCORE_SET = {
    "A": None,
    "D_mild": "mild",
    "D_wide": "wide",
    "B_mild": None,
    "B_wide": None,
    "C_mild": "mild",
    "C_wide": "wide",
}
CHANGED_CONDITIONS = tuple(c.name for c in TEST_CHANGES if c.name != "none")
N_EXTRA_MVTEC = 60
EXTRA_SEED = 0


@dataclass(frozen=True)
class TestItem:
    path: Path
    label: int
    defect_type: str
    source: str  # "test" or "extra"


def _list_sorted_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Missing directory: {directory}")
    return sorted(
        (p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda p: p.name,
    )


def _load_product_splits(
    product: str,
    max_size: int,
) -> tuple[list[Path], list[Path], list[TestItem]]:
    if product == "biscuit":
        root = Path("data/phone/biscuit")
        pool = _list_sorted_images(root / "train" / "good")
        if len(pool) < max_size:
            raise ValueError(f"Not enough biscuit train/good photos: {len(pool)} < {max_size}")
        test_items = (
            [TestItem(p, 0, "good", "test") for p in _list_sorted_images(root / "test" / "good")]
            + [TestItem(p, 1, "small", "test") for p in _list_sorted_images(root / "test" / "small")]
            + [TestItem(p, 1, "big", "test") for p in _list_sorted_images(root / "test" / "big")]
        )
        return pool, [], test_items

    root = Path("data/mvtec")
    train_paths = sorted((s.path for s in list_train_samples(root, product)), key=lambda p: p.name)
    if len(train_paths) < N_EXTRA_MVTEC + max_size:
        raise ValueError(
            f"Not enough train/good photos for '{product}': {len(train_paths)} < {N_EXTRA_MVTEC + max_size}"
        )
    extra_paths = random.Random(EXTRA_SEED).sample(train_paths, N_EXTRA_MVTEC)
    extra_set = set(extra_paths)
    pool = [p for p in train_paths if p not in extra_set]

    test_items = [
        TestItem(s.path, s.label, s.defect_type, "test")
        for s in list_test_samples(root, product)
    ] + [TestItem(p, 0, "good", "extra") for p in extra_paths]

    return pool, extra_paths, test_items


def choose_version(rows: Sequence[dict[str, object]]) -> str:
    """Choose the simplest eligible version within 0.02 of the lowest changed FAR mean."""
    by_ver = {str(r["version"]): r for r in rows}
    if "A" not in by_ver:
        raise ValueError("Missing baseline version 'A' in rows.")
    a = by_ver["A"]
    min_recall = float(a["unchanged_recall"]) - 0.05 - 1e-9
    min_auroc = float(a["unchanged_auroc"]) - 0.01 - 1e-9

    eligible: dict[str, dict[str, object]] = {"A": a}
    for v in VERSION_ORDER:
        if v == "A" or v not in by_ver:
            continue
        r = by_ver[v]
        if float(r["unchanged_recall"]) >= min_recall and float(r["unchanged_auroc"]) >= min_auroc:
            eligible[v] = r

    lowest_far = min(float(r["changed_far_mean"]) for r in eligible.values())
    for v in VERSION_ORDER:
        if v in eligible and float(eligible[v]["changed_far_mean"]) <= lowest_far + 0.02 + 1e-9:
            return v
    return "A"


def _evaluate_condition(
    test_items: Sequence[TestItem],
    scores: Sequence[float],
    threshold: float,
) -> dict[str, object]:
    labels = [it.label for it in test_items]
    auroc = image_auroc(labels, scores)
    ev = evaluate_threshold(labels, scores, threshold)

    test_only_good = [
        sc for it, sc in zip(test_items, scores) if it.source == "test" and it.label == 0
    ]
    test_only_fp = sum(1 for sc in test_only_good if sc > threshold)
    test_only_far = float(test_only_fp / len(test_only_good)) if test_only_good else 0.0

    by_defect: dict[str, dict[str, int]] = {}
    for it, sc in zip(test_items, scores):
        if it.label == 1:
            d = by_defect.setdefault(it.defect_type, {"detected": 0, "total": 0})
            d["total"] += 1
            if sc > threshold:
                d["detected"] += 1

    return {
        "image_auroc": auroc,
        "recall": float(ev["recall"]),
        "false_alarm_rate": float(ev["false_alarm_rate"]),
        "tp": int(ev["tp"]),
        "fn": int(ev["fn"]),
        "fp": int(ev["fp"]),
        "tn": int(ev["tn"]),
        "test_only_false_alarms": {
            "fp": test_only_fp,
            "n_good": len(test_only_good),
            "rate": test_only_far,
        },
        "detections_by_defect_type": by_defect,
    }


def _aggregate_product_rows(
    product_payload: dict[str, object],
    size: int,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    versions_data = product_payload["versions"]
    for v in VERSION_ORDER:
        seed_entries = versions_data[v][str(size)]
        unchanged_aurocs = [float(e["conditions"]["none"]["image_auroc"]) for e in seed_entries]
        unchanged_recalls = [float(e["conditions"]["none"]["recall"]) for e in seed_entries]
        unchanged_fars = [float(e["conditions"]["none"]["false_alarm_rate"]) for e in seed_entries]
        bank_secs = [float(e["bank_seconds"]) for e in seed_entries]

        cond_fars: dict[str, float] = {}
        cond_recalls: list[float] = []
        cond_aurocs: list[float] = []
        for cond_name in CHANGED_CONDITIONS:
            fars = [float(e["conditions"][cond_name]["false_alarm_rate"]) for e in seed_entries]
            recs = [float(e["conditions"][cond_name]["recall"]) for e in seed_entries]
            aurocs = [float(e["conditions"][cond_name]["image_auroc"]) for e in seed_entries]
            cond_fars[cond_name] = statistics.mean(fars)
            cond_recalls.append(statistics.mean(recs))
            cond_aurocs.append(statistics.mean(aurocs))

        rows.append(
            {
                "version": v,
                "unchanged_auroc": statistics.mean(unchanged_aurocs),
                "unchanged_recall": statistics.mean(unchanged_recalls),
                "unchanged_far": statistics.mean(unchanged_fars),
                "far_by_change": cond_fars,
                "changed_far_mean": statistics.mean(cond_fars.values()),
                "changed_recall_mean": statistics.mean(cond_recalls),
                "changed_auroc_mean": statistics.mean(cond_aurocs),
                "bank_seconds": statistics.mean(bank_secs),
            }
        )
    return rows


def _format_table(rows: Sequence[dict[str, object]]) -> list[str]:
    header = (
        "| Version | Unch AUROC | Unch Recall | Unch FAR | "
        + " | ".join(f"FAR {c}" for c in CHANGED_CONDITIONS)
        + " | Chg FAR Mean | Chg Recall Mean | Chg AUROC Mean | Bank (s) |"
    )
    sep = "|---|---:|---:|---:|" + "|".join("---:" for _ in CHANGED_CONDITIONS) + "|---:|---:|---:|---:|"
    lines = [header, sep]
    for r in rows:
        chg_cells = " | ".join(f"{100.0 * r['far_by_change'][c]:.1f}%" for c in CHANGED_CONDITIONS)
        lines.append(
            f"| {r['version']} | {r['unchanged_auroc']:.4f} | "
            f"{100.0 * r['unchanged_recall']:.1f}% | {100.0 * r['unchanged_far']:.1f}% | "
            f"{chg_cells} | {100.0 * r['changed_far_mean']:.1f}% | "
            f"{100.0 * r['changed_recall_mean']:.1f}% | {r['changed_auroc_mean']:.4f} | "
            f"{r['bank_seconds']:.2f} |"
        )
    return lines


def _build_practice_report(
    payloads: dict[str, dict[str, object]],
    sizes: Sequence[int],
) -> str:
    lines: list[str] = []
    lines.append("# Practice v5 Robustness Report")
    lines.append("")

    size20_overall: list[dict[str, object]] = []
    for sz in sizes:
        per_prod = {p: _aggregate_product_rows(payloads[p], sz) for p in ALLOWED_PRODUCTS}
        overall_rows: list[dict[str, object]] = []
        for idx, v in enumerate(VERSION_ORDER):
            prod_rows = [per_prod[p][idx] for p in ALLOWED_PRODUCTS]
            overall_rows.append(
                {
                    "version": v,
                    "unchanged_auroc": statistics.mean(float(r["unchanged_auroc"]) for r in prod_rows),
                    "unchanged_recall": statistics.mean(float(r["unchanged_recall"]) for r in prod_rows),
                    "unchanged_far": statistics.mean(float(r["unchanged_far"]) for r in prod_rows),
                    "far_by_change": {
                        c: statistics.mean(float(r["far_by_change"][c]) for r in prod_rows)
                        for c in CHANGED_CONDITIONS
                    },
                    "changed_far_mean": statistics.mean(float(r["changed_far_mean"]) for r in prod_rows),
                    "changed_recall_mean": statistics.mean(float(r["changed_recall_mean"]) for r in prod_rows),
                    "changed_auroc_mean": statistics.mean(float(r["changed_auroc_mean"]) for r in prod_rows),
                    "bank_seconds": statistics.mean(float(r["bank_seconds"]) for r in prod_rows),
                }
            )
        if sz == 20:
            size20_overall = overall_rows

        lines.append(f"## Mean Across Products (Size = {sz})")
        lines.append("")
        lines.extend(_format_table(overall_rows))
        lines.append("")

    for p in ALLOWED_PRODUCTS:
        lines.append(f"## Product: `{p}` (Size = 20)")
        lines.append("")
        lines.extend(_format_table(_aggregate_product_rows(payloads[p], 20)))
        lines.append("")

    chosen = choose_version(size20_overall)
    lines.append("## Chosen Version (Size = 20)")
    lines.append("")
    lines.append(f"**Chosen version**: **{chosen}**")
    lines.append("")
    return "\n".join(lines)


def run(
    products: Sequence[str] = ALLOWED_PRODUCTS,
    sizes: Sequence[int] = (10, 20),
    seeds: Sequence[int] = (42, 43, 44),
    results_root: Path | str = Path("results/v5_practice"),
    out_root: Path | str = Path("outputs/v5_practice"),
    extractor: PatchCoreExtractor | None = None,
) -> dict[str, dict[str, object]]:
    results_root = Path(results_root)
    out_root = Path(out_root)
    write_report = set(products) == set(ALLOWED_PRODUCTS) and 20 in sizes

    # Check existing output files before any work starts
    for p in products:
        for existing in (out_root / f"{p}_scores.csv", results_root / f"{p}.json"):
            if existing.exists():
                raise FileExistsError(f"Refusing to overwrite existing file: {existing}")
    if write_report and (results_root / "REPORT_PRACTICE.md").exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {results_root / 'REPORT_PRACTICE.md'}")

    if extractor is None:
        extractor = PatchCoreExtractor(pretrained=True).to("cpu")
    extractor.eval()

    out_root.mkdir(parents=True, exist_ok=True)
    results_root.mkdir(parents=True, exist_ok=True)

    max_size = max(sizes)
    all_payloads: dict[str, dict[str, object]] = {}

    for product in products:
        pool, extra_paths, test_items = _load_product_splits(product, max_size=max_size)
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
            v: {str(sz): [] for sz in sizes} for v in VERSION_ORDER
        }

        for seed in seeds:
            picked = random.Random(seed).sample(pool, max_size)
            picked_files[str(seed)] = [p.name for p in picked]

            for sz in sizes:
                subset = picked[:sz]
                images256 = [load_resized(p) for p in subset]

                t0 = time.perf_counter()
                res_none = learn_bank(
                    images256,
                    extractor,
                    bank_copies=(),
                    score_copies={"mild": COPY_SETS["mild"], "wide": COPY_SETS["wide"]},
                )
                print(f"[{product}] seed={seed} size={sz} bank=none learned in {time.perf_counter() - t0:.2f}s")

                t0 = time.perf_counter()
                res_mild = learn_bank(
                    images256,
                    extractor,
                    bank_copies=COPY_SETS["mild"],
                    score_copies={"mild": COPY_SETS["mild"]},
                )
                print(f"[{product}] seed={seed} size={sz} bank=mild learned in {time.perf_counter() - t0:.2f}s")

                t0 = time.perf_counter()
                res_wide = learn_bank(
                    images256,
                    extractor,
                    bank_copies=COPY_SETS["wide"],
                    score_copies={"wide": COPY_SETS["wide"]},
                )
                print(f"[{product}] seed={seed} size={sz} bank=wide learned in {time.perf_counter() - t0:.2f}s")

                banks = {"none": res_none, "mild": res_mild, "wide": res_wide}
                scores_by_bank_cond: dict[tuple[str, str], list[float]] = {}
                for b_name, b_res in banks.items():
                    for cond in TEST_CHANGES:
                        cond_scores = [
                            score_patches(patches, b_res.bank) for patches in test_patches[cond.name]
                        ]
                        scores_by_bank_cond[(b_name, cond.name)] = cond_scores
                        for it, sc in zip(test_items, cond_scores):
                            csv_rows.append(
                                [
                                    seed,
                                    sz,
                                    b_name,
                                    cond.name,
                                    it.path.name,
                                    it.source,
                                    it.defect_type,
                                    it.label,
                                    f"{sc:.8f}",
                                ]
                            )

                for v in VERSION_ORDER:
                    b_name = VERSION_BANK[v]
                    b_res = banks[b_name]
                    thr = threshold_from(b_res, VERSION_SCORE_SET[v])
                    cond_metrics = {
                        cond.name: _evaluate_condition(
                            test_items, scores_by_bank_cond[(b_name, cond.name)], thr
                        )
                        for cond in TEST_CHANGES
                    }
                    versions_payload[v][str(sz)].append(
                        {
                            "seed": seed,
                            "threshold": thr,
                            "bank_seconds": b_res.bank_seconds,
                            "scoring_seconds": b_res.scoring_seconds,
                            "conditions": cond_metrics,
                        }
                    )

        del test_patches

        csv_path = out_root / f"{product}_scores.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["seed", "size", "bank", "condition", "file", "source", "defect_type", "label", "score"]
            )
            writer.writerows(csv_rows)

        payload: dict[str, object] = {
            "product": product,
            "settings": {
                "sizes": list(sizes),
                "seeds": list(seeds),
                "test_changes": [c.name for c in TEST_CHANGES],
            },
            "picked_files": picked_files,
            "extra_files": [p.name for p in extra_paths],
            "versions": versions_payload,
        }
        (results_root / f"{product}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        all_payloads[product] = payload

    if write_report:
        report_md = _build_practice_report(all_payloads, sizes)
        (results_root / "REPORT_PRACTICE.md").write_text(report_md, encoding="utf-8")

    return all_payloads


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v5 practice robustness experiment.")
    parser.add_argument("--products", nargs="+", choices=ALLOWED_PRODUCTS, default=list(ALLOWED_PRODUCTS))
    parser.add_argument("--sizes", nargs="+", type=int, default=[10, 20])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--results", type=Path, default=Path("results/v5_practice"))
    parser.add_argument("--out", type=Path, default=Path("outputs/v5_practice"))
    args = parser.parse_args()
    run(
        products=args.products,
        sizes=args.sizes,
        seeds=args.seeds,
        results_root=args.results,
        out_root=args.out,
    )


if __name__ == "__main__":
    main()
