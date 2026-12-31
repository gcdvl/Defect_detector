"""Unit tests for scripts.evaluate_phone_photos using synthetic images."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from defect.patchcore import PatchCoreExtractor
from scripts.evaluate_phone_photos import evaluate_rule, run


def _save_unique_img(path: Path, seed_val: int, defect: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed_val)
    arr = rng.integers(100, 140, size=(64, 64, 3), dtype=np.uint8)
    if defect:
        arr[16:48, 16:48, 0] = 250
    Image.fromarray(arr).save(path)


def _make_phone_dataset(root: Path, counts: dict[str, int] | None = None) -> Path:
    counts = counts or {"train/good": 30, "test/good": 20, "test/small": 10, "test/big": 10}
    counter = 1
    for rel, n in counts.items():
        is_defect = rel in ("test/small", "test/big")
        for i in range(n):
            _save_unique_img(root / rel / f"img_{i:03d}.png", seed_val=counter, defect=is_defect)
            counter += 1
    return root


def test_run_writes_files_counts_and_error_heatmaps(tmp_path: Path) -> None:
    data_root = _make_phone_dataset(tmp_path / "phone")
    out_root = tmp_path / "outputs"
    results_root = tmp_path / "results"
    extractor = PatchCoreExtractor(pretrained=False)

    payload = run(
        data_root=data_root,
        out_root=out_root,
        results_root=results_root,
        extractor=extractor,
    )

    json_path = results_root / "biscuit.json"
    csv_path = results_root / "biscuit_scores.csv"
    report_path = results_root / "REPORT_V4.md"
    assert json_path.is_file()
    assert csv_path.is_file()
    assert report_path.is_file()

    all_heatmaps = list((out_root / "heatmaps").glob("*.png"))
    assert len(all_heatmaps) == 40

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 40

    tp = sum(1 for r in rows if int(r["label"]) == 1 and r["verdict"] == "DEFECT")
    fp = sum(1 for r in rows if int(r["label"]) == 0 and r["verdict"] == "DEFECT")
    tn = sum(1 for r in rows if int(r["label"]) == 0 and r["verdict"] == "OK")
    fn = sum(1 for r in rows if int(r["label"]) == 1 and r["verdict"] == "OK")

    saved = json.loads(json_path.read_text(encoding="utf-8"))
    ev = saved["threshold_eval"]
    assert (ev["tp"], ev["fp"], ev["tn"], ev["fn"]) == (tp, fp, tn, fn)

    expected_error_files = {
        f"{r['group']}_{Path(r['file']).stem}_{r['verdict']}.png"
        for r in rows
        if (int(r["label"]) == 1 and r["verdict"] == "OK")
        or (int(r["label"]) == 0 and r["verdict"] == "DEFECT")
    }
    actual_error_files = {p.name for p in (results_root / "heatmaps").glob("*.png")}
    assert actual_error_files == expected_error_files
    assert len(payload["misses"]) == fn
    assert len(payload["false_alarms"]) == fp


def test_refuses_wrong_counts_duplicate_photo_and_second_run(tmp_path: Path) -> None:
    extractor = PatchCoreExtractor(pretrained=False)

    # Wrong counts
    bad_counts_root = _make_phone_dataset(
        tmp_path / "bad_counts",
        counts={"train/good": 29, "test/good": 20, "test/small": 10, "test/big": 10},
    )
    with pytest.raises(ValueError, match="Unexpected image counts"):
        run(bad_counts_root, tmp_path / "out1", tmp_path / "res1", extractor=extractor)

    # Byte-identical duplicate photo
    dup_root = _make_phone_dataset(tmp_path / "dup")
    shutil.copy2(dup_root / "train" / "good" / "img_000.png", dup_root / "test" / "good" / "img_000.png")
    with pytest.raises(ValueError, match="Duplicate"):
        run(dup_root, tmp_path / "out2", tmp_path / "res2", extractor=extractor)

    # Second run refuses to overwrite
    ok_root = _make_phone_dataset(tmp_path / "ok")
    out_ok = tmp_path / "out_ok"
    res_ok = tmp_path / "res_ok"
    run(ok_root, out_ok, res_ok, extractor=extractor)
    with pytest.raises(FileExistsError):
        run(ok_root, out_ok, res_ok, extractor=extractor)


def test_rule_boundaries() -> None:
    exact = evaluate_rule(0.85, 16, 4)
    assert exact["passed"] is True
    assert exact["auroc_pass"] is True
    assert exact["detections_pass"] is True
    assert exact["false_alarms_pass"] is True

    assert evaluate_rule(0.8499, 16, 4)["passed"] is False
    assert evaluate_rule(0.85, 15, 4)["passed"] is False
    assert evaluate_rule(0.85, 16, 5)["passed"] is False
