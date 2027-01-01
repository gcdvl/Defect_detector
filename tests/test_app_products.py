"""End-to-end test: learn a product through the app handlers, then check a photo with it."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("gradio")

import app as demo_app  # noqa: E402
from defect.patchcore import PatchCoreExtractor  # noqa: E402


def test_learned_product_appears_and_works(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(demo_app, "PRODUCTS_ROOT", tmp_path / "products")
    monkeypatch.setattr(demo_app, "_EXTRACTOR", PatchCoreExtractor(pretrained=False))
    monkeypatch.setattr(demo_app, "_ASSETS", {})

    rng = np.random.default_rng(42)
    photos = []
    for i in range(20):
        path = tmp_path / f"good_{i:02d}.png"
        Image.fromarray(rng.integers(100, 150, size=(64, 64, 3), dtype=np.uint8)).save(path)
        photos.append(str(path))

    message, _ = demo_app.add_product_handler("new_part", photos[:3], progress=lambda *a, **k: None)
    assert message.startswith("Error")
    assert "new_part" not in demo_app.available_products()

    message, update = demo_app.add_product_handler("new_part", photos, progress=lambda *a, **k: None)
    assert message.startswith("Learned")
    assert update["value"] == "new_part"
    assert "new_part" in demo_app.refresh_products()["choices"]

    threshold = demo_app.on_category_change("new_part")[0]["value"]
    overlay, _, verdict, _, score, category = demo_app.run_inference("new_part", photos[0], threshold)
    assert overlay.size == (224, 224)
    assert verdict == ("DEFECT" if score > threshold else "OK")
    assert category == "new_part"

    message_cc, update_cc = demo_app.add_product_handler(
        "new_part_cc",
        photos,
        changed_copies=True,
        progress=lambda *a, **k: None,
    )
    assert message_cc.startswith("Learned")
    assert "Learned with changed copies." in message_cc
    assert update_cc["value"] == "new_part_cc"
    assert "new_part_cc" in demo_app.refresh_products()["choices"]


@pytest.fixture
def clean_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(demo_app, "PRODUCTS_ROOT", tmp_path / "products")
    monkeypatch.setattr(demo_app, "_EXTRACTOR", PatchCoreExtractor(pretrained=False))
    monkeypatch.setattr(demo_app, "_ASSETS", {})
    return tmp_path


def _save_photos(folder: Path, count: int) -> list[str]:
    rng = np.random.default_rng(7)
    photos = []
    for i in range(count):
        path = folder / f"photo_{i:02d}.png"
        Image.fromarray(rng.integers(100, 150, size=(64, 64, 3), dtype=np.uint8)).save(path)
        photos.append(str(path))
    return photos


def test_result_card_verdicts() -> None:
    assert "DEFECT" in demo_app.result_card(2.0, 1.0, 1.0)
    for score in (0.5, 1.0):  # a score exactly at the limit is OK
        card = demo_app.result_card(score, 1.0, 1.0)
        assert "OK" in card
        assert "DEFECT" not in card
    assert "No result yet" in demo_app.result_card(None, 0.0, None)


def test_card_escapes_html() -> None:
    card = demo_app._card("info", "<b>title</b>", "<script>text</script>")
    assert "<b>" not in card and "<script>" not in card
    assert "&lt;b&gt;" in card and "&lt;script&gt;" in card


def test_photo_count_text() -> None:
    assert "at least 20" in demo_app.photo_count_text(None)
    assert "8 more" in demo_app.photo_count_text(["x"] * 12)
    for count in (20, 25):
        assert f"{count} photos" in demo_app.photo_count_text(["x"] * count)
        assert "Ready to learn" in demo_app.photo_count_text(["x"] * count)


def test_check_photo_needs_product_and_photo(clean_app: Path) -> None:
    overlay, card, score, category = demo_app.check_photo_ui(None, None, 1.0)
    assert "No product yet" in card
    assert (overlay, score, category) == (None, None, None)
    overlay, card, score, category = demo_app.check_photo_ui("some_part", None, 1.0)
    assert "No photo yet" in card
    assert (overlay, score, category) == (None, None, None)


def test_learn_check_and_move_limit(clean_app: Path) -> None:
    photos = _save_photos(clean_app, 20)

    def no_progress(*args, **kwargs) -> None:
        return None

    card, _ = demo_app.learn_ui("ui_part", photos[:3], False, no_progress)
    assert "Could not learn this product" in card
    assert "ui_part" not in demo_app.available_products()

    card, update = demo_app.learn_ui("ui_part", photos, False, no_progress)
    assert "ui_part is ready" in card
    assert update["value"] == "ui_part"

    limit = float(demo_app._ensure_product("ui_part")["threshold"])
    _, _, verdict, _, expected_score, _ = demo_app.run_inference("ui_part", photos[0], limit)
    overlay, card, score, category = demo_app.check_photo_ui("ui_part", photos[0], limit)
    assert overlay is not None
    assert category == "ui_part"
    assert score == pytest.approx(expected_score)
    assert f"Score {expected_score:.3f}" in card
    assert ("DEFECT" in card) == (verdict == "DEFECT")

    assert "DEFECT" in demo_app.move_limit_ui(score, "ui_part", "ui_part", score * 0.5)
    assert "DEFECT" not in demo_app.move_limit_ui(score, "ui_part", "ui_part", score * 2.0)
    assert "No result yet" in demo_app.move_limit_ui(score, "other_part", "ui_part", score)
