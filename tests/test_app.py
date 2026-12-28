"""Integration tests for app.py PatchCore demo against saved outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

gradio = pytest.importorskip("gradio")

import app as demo_app  # noqa: E402

CATEGORIES = ("bottle", "carpet", "transistor")


@pytest.mark.parametrize("category", CATEGORIES)
def test_app_matches_saved_scores_and_verdict(category: str) -> None:
    scores_csv = Path("outputs/patchcore") / category / "scores.csv"
    bank_pt = Path("outputs/patchcore") / category / "memory_bank.pt"
    heatmaps_npy = Path("outputs/patchcore") / category / "heatmaps.npy"
    res_json = Path("results/patchcore") / f"{category}.json"

    if not (scores_csv.is_file() and bank_pt.is_file() and heatmaps_npy.is_file() and res_json.is_file()):
        pytest.skip(f"Missing saved PatchCore outputs/results for {category}")

    with scores_csv.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    good_row = next((r for r in rows if int(r["label"]) == 0), None)
    defect_row = next((r for r in rows if int(r["label"]) == 1), None)
    if good_row is None or defect_row is None:
        pytest.skip(f"Missing good or defect test row in {scores_csv}")

    for row in (good_row, defect_row):
        if not Path(row["path"]).is_file():
            pytest.skip(f"Missing MVTec test image: {row['path']}")

    with res_json.open("r", encoding="utf-8") as f:
        threshold = float(json.load(f)["deployable_threshold"]["threshold"])

    for row in (good_row, defect_row):
        expected_score = float(row["score"])
        expected_verdict = "DEFECT" if expected_score > threshold else "OK"

        overlay, score_str, verdict, _, raw_score, ret_cat = demo_app.run_inference(
            category,
            row["path"],
            threshold,
        )

        assert overlay is not None
        assert ret_cat == category
        assert float(score_str) == pytest.approx(expected_score, abs=1e-5)
        assert raw_score == pytest.approx(expected_score, abs=1e-5)
        assert verdict == expected_verdict


def test_build_demo() -> None:
    for category in CATEGORIES:
        bank_pt = Path("outputs/patchcore") / category / "memory_bank.pt"
        heatmaps_npy = Path("outputs/patchcore") / category / "heatmaps.npy"
        res_json = Path("results/patchcore") / f"{category}.json"
        if not (bank_pt.is_file() and heatmaps_npy.is_file() and res_json.is_file()):
            pytest.skip(f"Missing saved PatchCore outputs/results for {category}")

    demo = demo_app.build_demo()
    assert isinstance(demo, gradio.Blocks)
