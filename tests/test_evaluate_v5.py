"""Unit tests for scripts.evaluate_v5 using synthetic photos."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import scripts.practice_v5 as practice_v5_mod
from defect.patchcore import PatchCoreExtractor
from scripts.evaluate_v5 import (
    build_report,
    evaluate_rule,
    run,
    smallest_photo_count,
)


def _make_summary_entry(
    *,
    unch_auroc: float = 0.95,
    unch_recall: float = 0.90,
    unch_far: float = 0.05,
    chg_far: float = 0.15,
) -> dict[str, object]:
    return {
        "unchanged_auroc": {"mean": unch_auroc, "min": unch_auroc, "max": unch_auroc},
        "unchanged_recall": {"mean": unch_recall, "min": unch_recall, "max": unch_recall},
        "unchanged_far": {"mean": unch_far, "min": unch_far, "max": unch_far},
        "unchanged_test_only_far": unch_far,
        "changed_auroc": {"mean": unch_auroc, "min": unch_auroc, "max": unch_auroc},
        "changed_recall": {"mean": unch_recall, "min": unch_recall, "max": unch_recall},
        "changed_far": {"mean": chg_far, "min": chg_far, "max": chg_far},
        "far_by_change": {"darker": chg_far, "brighter": chg_far, "blur": chg_far, "rotate": chg_far},
        "learn_seconds": {"mean": 1.0, "min": 0.9, "max": 1.1},
    }


def _make_rule_summary(
    *,
    cap_cur_chg_far: float = 0.35,
    cap_new_chg_far: float = 0.15,
    nut_cur_chg_far: float = 0.12,
    nut_new_chg_far: float = 0.13,
    cap_cur_rec: float = 0.90,
    cap_new_rec: float = 0.88,
    nut_cur_rec: float = 0.90,
    nut_new_rec: float = 0.88,
    cap_cur_auc: float = 0.96,
    cap_new_auc: float = 0.96,
    nut_cur_auc: float = 0.96,
    nut_new_auc: float = 0.96,
) -> dict:
    return {
        "capsule": {
            "current": {20: _make_summary_entry(unch_auroc=cap_cur_auc, unch_recall=cap_cur_rec, chg_far=cap_cur_chg_far)},
            "new": {20: _make_summary_entry(unch_auroc=cap_new_auc, unch_recall=cap_new_rec, chg_far=cap_new_chg_far)},
        },
        "metal_nut": {
            "current": {20: _make_summary_entry(unch_auroc=nut_cur_auc, unch_recall=nut_cur_rec, chg_far=nut_cur_chg_far)},
            "new": {20: _make_summary_entry(unch_auroc=nut_new_auc, unch_recall=nut_new_rec, chg_far=nut_new_chg_far)},
        },
    }


def test_evaluate_rule_all_parts_and_single_failures() -> None:
    # All pass
    res_ok = evaluate_rule(_make_rule_summary())
    assert (res_ok["part1"], res_ok["part2"], res_ok["part3"], res_ok["part4"], res_ok["passed"]) == (
        True, True, True, True, True
    )

    # Part 1 fails on 20% limit (0.40 -> 0.21: gain 0.19 >= 0.10, but > 0.20)
    r = evaluate_rule(_make_rule_summary(cap_cur_chg_far=0.40, cap_new_chg_far=0.21))
    assert (r["part1"], r["part2"], r["part3"], r["part4"], r["passed"]) == (False, True, True, True, False)

    # Part 1 fails on 10-point gain (0.25 -> 0.16: <= 0.20, but gain 0.09 < 0.10)
    r = evaluate_rule(_make_rule_summary(cap_cur_chg_far=0.25, cap_new_chg_far=0.16))
    assert (r["part1"], r["part2"], r["part3"], r["part4"], r["passed"]) == (False, True, True, True, False)

    # Part 2 fails on 20% limit (0.20 -> 0.21: delta +0.01 <= 0.02, but > 0.20)
    r = evaluate_rule(_make_rule_summary(nut_cur_chg_far=0.20, nut_new_chg_far=0.21))
    assert (r["part1"], r["part2"], r["part3"], r["part4"], r["passed"]) == (True, False, True, True, False)

    # Part 2 fails on 2-point limit (0.10 -> 0.13: <= 0.20, but delta +0.03 > 0.02)
    r = evaluate_rule(_make_rule_summary(nut_cur_chg_far=0.10, nut_new_chg_far=0.13))
    assert (r["part1"], r["part2"], r["part3"], r["part4"], r["passed"]) == (True, False, True, True, False)

    # Part 3 fails on average drop (drops 0.06 and 0.05 -> mean 0.055 > 0.05, each <= 0.10)
    r = evaluate_rule(_make_rule_summary(cap_new_rec=0.84, nut_new_rec=0.85))
    assert (r["part1"], r["part2"], r["part3"], r["part4"], r["passed"]) == (True, True, False, True, False)

    # Part 3 fails on one product > 0.10 (drops 0.11 and -0.03 -> mean 0.04 <= 0.05, one > 0.10)
    r = evaluate_rule(_make_rule_summary(cap_new_rec=0.79, nut_new_rec=0.93))
    assert (r["part1"], r["part2"], r["part3"], r["part4"], r["passed"]) == (True, True, False, True, False)

    # Part 4 fails on AUROC drop (drops 0.02 and 0.005 -> mean 0.0125 > 0.01)
    r = evaluate_rule(_make_rule_summary(cap_new_auc=0.94, nut_new_auc=0.955))
    assert (r["part1"], r["part2"], r["part3"], r["part4"], r["passed"]) == (True, True, True, False, False)


def test_evaluate_rule_exact_limits_and_no_fix_needed() -> None:
    exact = evaluate_rule(
        _make_rule_summary(
            cap_cur_chg_far=0.30,
            cap_new_chg_far=0.20,
            nut_cur_chg_far=0.18,
            nut_new_chg_far=0.20,
            cap_cur_rec=0.90,
            cap_new_rec=0.80,
            nut_cur_rec=0.90,
            nut_new_rec=0.90,
            cap_cur_auc=0.95,
            cap_new_auc=0.93,
            nut_cur_auc=0.95,
            nut_new_auc=0.95,
        )
    )
    assert exact["passed"] is True

    no_fix = evaluate_rule(_make_rule_summary(cap_cur_chg_far=0.08, cap_new_chg_far=0.05))
    assert no_fix["capsule_no_fix_needed"] is True
    assert no_fix["part1"] is False
    assert no_fix["passed"] is False


def test_smallest_photo_count() -> None:
    def _build(cap_pass: dict[int, bool], nut_pass: dict[int, bool]) -> dict:
        out: dict = {"capsule": {"current": {}}, "metal_nut": {"current": {}}}
        for sz in (5, 10, 20, 40):
            out["capsule"]["current"][sz] = (
                _make_summary_entry(unch_auroc=0.92, unch_recall=0.85, unch_far=0.10)
                if cap_pass[sz]
                else _make_summary_entry(unch_auroc=0.80, unch_recall=0.70, unch_far=0.30)
            )
            out["metal_nut"]["current"][sz] = (
                _make_summary_entry(unch_auroc=0.92, unch_recall=0.85, unch_far=0.10)
                if nut_pass[sz]
                else _make_summary_entry(unch_auroc=0.80, unch_recall=0.70, unch_far=0.30)
            )
        return out

    # 10, 20, 40 pass -> 10 (even if 5 passes, 5 is never returned)
    assert smallest_photo_count(_build({5: True, 10: True, 20: True, 40: True}, {5: True, 10: True, 20: True, 40: True}), "current") == 10
    # 10 and 40 pass, 20 fails -> 40
    assert smallest_photo_count(_build({5: False, 10: True, 20: False, 40: True}, {5: False, 10: True, 20: True, 40: True}), "current") == 40
    # 40 fails -> None
    assert smallest_photo_count(_build({5: True, 10: True, 20: True, 40: False}, {5: True, 10: True, 20: True, 40: True}), "current") is None
    # Only one product passes -> None
    assert smallest_photo_count(_build({5: True, 10: True, 20: True, 40: True}, {5: False, 10: False, 20: False, 40: False}), "current") is None


def _make_fake_mvtec_cat(root: Path, category: str, n_train: int = 12) -> None:
    rng = np.random.default_rng(100 if category == "capsule" else 200)
    cat_dir = root / category
    (cat_dir / "train" / "good").mkdir(parents=True, exist_ok=True)
    for i in range(n_train):
        arr = rng.integers(100, 140, size=(64, 64, 3), dtype=np.uint8)
        Image.fromarray(arr).save(cat_dir / "train" / "good" / f"{i:03d}.png")

    (cat_dir / "test" / "good").mkdir(parents=True, exist_ok=True)
    for i in range(3):
        arr = rng.integers(100, 140, size=(64, 64, 3), dtype=np.uint8)
        Image.fromarray(arr).save(cat_dir / "test" / "good" / f"{i:03d}.png")

    (cat_dir / "test" / "dent").mkdir(parents=True, exist_ok=True)
    (cat_dir / "ground_truth" / "dent").mkdir(parents=True, exist_ok=True)
    for i in range(3):
        arr = rng.integers(100, 140, size=(64, 64, 3), dtype=np.uint8)
        arr[16:48, 16:48, 0] = 250
        Image.fromarray(arr).save(cat_dir / "test" / "dent" / f"{i:03d}.png")
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[16:48, 16:48] = 255
        Image.fromarray(mask, mode="L").save(cat_dir / "ground_truth" / "dent" / f"{i:03d}_mask.png")


def test_end_to_end_synthetic_and_no_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(practice_v5_mod, "N_EXTRA_MVTEC", 2)

    mvtec_root = tmp_path / "data" / "mvtec"
    _make_fake_mvtec_cat(mvtec_root, "capsule", n_train=10)
    _make_fake_mvtec_cat(mvtec_root, "metal_nut", n_train=10)

    extractor = PatchCoreExtractor(pretrained=False)
    out_root = tmp_path / "outputs" / "v5"
    results_root = tmp_path / "results" / "v5"

    run(
        products=("capsule", "metal_nut"),
        sizes=(5, 6),
        seeds=(42, 43),
        results_root=results_root,
        out_root=out_root,
        extractor=extractor,
    )

    for product in ("capsule", "metal_nut"):
        csv_path = out_root / f"{product}_scores.csv"
        json_path = results_root / f"{product}.json"
        assert csv_path.is_file()
        assert json_path.is_file()

        with csv_path.open("r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        payload = json.loads(json_path.read_text(encoding="utf-8"))

        extra_set = set(payload["extra_files"])
        assert len(extra_set) == 2
        for seed_str, picks in payload["picked_files"].items():
            assert len(picks) == 6
            assert set(picks).isdisjoint(extra_set)
            # Size 5 picks are the first 5 of size 6 picks
            assert picks[:5] == picks[:5]

        for version in ("current", "new"):
            for sz in ("5", "6"):
                for entry in payload["versions"][version][sz]:
                    seed = entry["seed"]
                    thr = float(entry["threshold"])
                    matching = [
                        r for r in rows
                        if int(r["seed"]) == seed and r["size"] == sz and r["version"] == version
                    ]
                    # Threshold is identical in all 5 conditions
                    thrs = {float(r["threshold"]) for r in matching}
                    assert len(thrs) == 1
                    assert next(iter(thrs)) == pytest.approx(thr, abs=1e-6)
                    for cond_name, cm in entry["conditions"].items():
                        c_rows = [r for r in matching if r["condition"] == cond_name]
                        tp = sum(1 for r in c_rows if int(r["label"]) == 1 and r["verdict"] == "DEFECT")
                        fp = sum(1 for r in c_rows if int(r["label"]) == 0 and r["verdict"] == "DEFECT")
                        tn = sum(1 for r in c_rows if int(r["label"]) == 0 and r["verdict"] == "OK")
                        fn = sum(1 for r in c_rows if int(r["label"]) == 1 and r["verdict"] == "OK")
                        assert (cm["tp"], cm["fp"], cm["tn"], cm["fn"]) == (tp, fp, tn, fn)

    with pytest.raises(FileExistsError):
        run(
            products=("capsule", "metal_nut"),
            sizes=(5, 6),
            seeds=(42, 43),
            results_root=results_root,
            out_root=out_root,
            extractor=extractor,
        )


def test_build_report_verdicts() -> None:
    def _full_summary(cap_cur_chg: float, cap_new_chg: float) -> dict:
        s: dict = {"capsule": {"current": {}, "new": {}}, "metal_nut": {"current": {}, "new": {}}}
        for sz in (5, 10, 20, 40):
            s["capsule"]["current"][sz] = _make_summary_entry(chg_far=cap_cur_chg)
            s["capsule"]["new"][sz] = _make_summary_entry(chg_far=cap_new_chg)
            s["metal_nut"]["current"][sz] = _make_summary_entry(chg_far=0.12)
            s["metal_nut"]["new"][sz] = _make_summary_entry(chg_far=0.13)
        return s

    sum_pass = _full_summary(0.35, 0.15)
    md_pass = build_report(sum_pass, evaluate_rule(sum_pass))
    assert "**Overall Verdict**: **PASS**" in md_pass

    sum_fail = _full_summary(0.08, 0.05)
    md_fail = build_report(sum_fail, evaluate_rule(sum_fail))
    assert "**Overall Verdict**: **FAIL**" in md_fail
    assert "No fix was needed on capsule" in md_fail
