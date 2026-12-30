"""Unit tests for scripts.evaluate_new_product using synthetic data."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from defect.patchcore import PatchCoreExtractor
from scripts.evaluate_new_product import evaluate_rule, pick_photos, run


def _make_fake_category(root: Path, category: str = "widget", n_train: int = 50) -> Path:
    rng = np.random.default_rng(123)
    cat_dir = root / category

    train_dir = cat_dir / "train" / "good"
    train_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_train):
        arr = rng.integers(100, 140, size=(64, 64, 3), dtype=np.uint8)
        Image.fromarray(arr).save(train_dir / f"{i:03d}.png")

    good_dir = cat_dir / "test" / "good"
    good_dir.mkdir(parents=True, exist_ok=True)
    for i in range(6):
        arr = rng.integers(100, 140, size=(64, 64, 3), dtype=np.uint8)
        Image.fromarray(arr).save(good_dir / f"{i:03d}.png")

    for defect_type in ("crack", "hole"):
        def_dir = cat_dir / "test" / defect_type
        gt_dir = cat_dir / "ground_truth" / defect_type
        def_dir.mkdir(parents=True, exist_ok=True)
        gt_dir.mkdir(parents=True, exist_ok=True)
        for i in range(6):
            arr = rng.integers(100, 140, size=(64, 64, 3), dtype=np.uint8)
            arr[16:48, 16:48, 0] = 250
            Image.fromarray(arr).save(def_dir / f"{i:03d}.png")

            mask = np.zeros((64, 64), dtype=np.uint8)
            mask[16:48, 16:48] = 255
            Image.fromarray(mask, mode="L").save(gt_dir / f"{i:03d}_mask.png")

    return root


def test_pick_photos_repeatable_and_distinct(tmp_path: Path) -> None:
    data_root = _make_fake_category(tmp_path / "mvtec", n_train=50)

    p42_a = pick_photos(data_root, "widget", seed=42)
    p42_b = pick_photos(data_root, "widget", seed=42)
    p43 = pick_photos(data_root, "widget", seed=43)

    assert len(p42_a) == 40
    assert p42_a == p42_b
    assert p42_a != p43
    assert all(p.parent == data_root / "widget" / "train" / "good" for p in p42_a)

    small_root = _make_fake_category(tmp_path / "small_mvtec", n_train=39)
    with pytest.raises(ValueError, match="40"):
        pick_photos(small_root, "widget", seed=42)


def test_run_writes_files_and_counts_match_csv(tmp_path: Path) -> None:
    data_root = _make_fake_category(tmp_path / "mvtec", n_train=50)
    out_root = tmp_path / "outputs"
    results_root = tmp_path / "results"
    extractor = PatchCoreExtractor(pretrained=False)

    run(
        data_root=data_root,
        category="widget",
        out_root=out_root,
        results_root=results_root,
        seeds=(42, 43),
        extractor=extractor,
    )

    json_path = results_root / "widget.json"
    csv_path = results_root / "widget_scores.csv"
    report_path = results_root / "REPORT_V3.md"
    assert json_path.is_file()
    assert csv_path.is_file()
    assert report_path.is_file()

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # 2 seeds * (6 good + 6 crack + 6 hole = 18 test photos) = 36 rows
    assert len(rows) == 36

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    for seed_entry in payload["per_seed"]:
        seed = seed_entry["seed"]
        seed_rows = [r for r in rows if int(r["seed"]) == seed]
        tp = sum(1 for r in seed_rows if int(r["label"]) == 1 and r["verdict"] == "DEFECT")
        fp = sum(1 for r in seed_rows if int(r["label"]) == 0 and r["verdict"] == "DEFECT")
        tn = sum(1 for r in seed_rows if int(r["label"]) == 0 and r["verdict"] == "OK")
        fn = sum(1 for r in seed_rows if int(r["label"]) == 1 and r["verdict"] == "OK")

        ev = seed_entry["threshold_eval"]
        assert (ev["tp"], ev["fp"], ev["tn"], ev["fn"]) == (tp, fp, tn, fn)

        for defect_type, dt_counts in seed_entry["per_defect_type"].items():
            dt_rows = [r for r in seed_rows if r["defect_type"] == defect_type]
            assert dt_counts["total"] == len(dt_rows)
            assert dt_counts["detected"] == sum(1 for r in dt_rows if r["verdict"] == "DEFECT")


def test_second_run_refuses_to_overwrite(tmp_path: Path) -> None:
    data_root = _make_fake_category(tmp_path / "mvtec", n_train=50)
    out_root = tmp_path / "outputs"
    results_root = tmp_path / "results"
    extractor = PatchCoreExtractor(pretrained=False)

    run(
        data_root=data_root,
        category="widget",
        out_root=out_root,
        results_root=results_root,
        seeds=(42, 43),
        extractor=extractor,
    )

    with pytest.raises(FileExistsError):
        run(
            data_root=data_root,
            category="widget",
            out_root=out_root,
            results_root=results_root,
            seeds=(42, 43),
            extractor=extractor,
        )


def test_success_rule_boundaries() -> None:
    exact = evaluate_rule(0.90, 0.80, 0.20)
    assert exact["passed"] is True
    assert exact["auroc_pass"] is True
    assert exact["recall_pass"] is True
    assert exact["far_pass"] is True

    assert evaluate_rule(0.8999, 0.80, 0.20)["passed"] is False
    assert evaluate_rule(0.90, 0.7999, 0.20)["passed"] is False
    assert evaluate_rule(0.90, 0.80, 0.2001)["passed"] is False
