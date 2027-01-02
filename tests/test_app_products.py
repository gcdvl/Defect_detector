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
    assert "Defect" in demo_app.result_card(2.0, 1.0)
    for score in (0.5, 1.0):  # a score exactly at the limit is OK
        card = demo_app.result_card(score, 1.0)
        assert "OK" in card
        assert "Defect" not in card
    assert "No result yet" in demo_app.result_card(None, 0.0)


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
    for category, title in ((None, "No product yet"), ("some_part", "No photo yet")):
        picture, card, _, view, last_category = demo_app.check_photo_ui(category, None, 1.0)
        assert title in card
        assert (picture, view, last_category) == (None, None, None)


def _red_pixels(picture: Image.Image) -> int:
    pixels = np.asarray(picture).astype(int)
    return int((pixels[..., 0] - pixels[..., 1] > 30).sum())


def test_red_spot_only_when_defect() -> None:
    photo = np.full((660, 660, 3), 0.5, dtype=np.float32)
    yy, xx = np.mgrid[:224, :224]
    heatmap = (2.0 * np.exp(-((yy - 50) ** 2 + (xx - 160) ** 2) / (2 * 8.0**2))).astype(np.float32)
    picture = demo_app._render_spot(photo, heatmap, 1.0)
    red = np.asarray(picture).astype(int)
    rows, cols = np.nonzero(red[..., 0] - red[..., 1] > 30)
    assert rows.mean() == pytest.approx(50.5 * 660 / 224, abs=3)
    assert cols.mean() == pytest.approx(160.5 * 660 / 224, abs=3)
    assert rows.max() - rows.min() < 80 and cols.max() - cols.min() < 80
    assert _red_pixels(demo_app._render_spot(photo, heatmap, 2.0)) == 0  # exactly at the limit is OK
    assert _red_pixels(demo_app._render_spot(photo, heatmap, 1.99999)) > 100  # barely over is still visible


def test_full_heatmap_is_grey_when_normal_and_red_when_unusual() -> None:
    photo = np.full((660, 660, 3), 0.5, dtype=np.float32)
    normal = demo_app._render_full_heatmap(photo, np.full((224, 224), 0.6, dtype=np.float32), 0.5, 2.0)
    unusual = demo_app._render_full_heatmap(photo, np.full((224, 224), 1.9, dtype=np.float32), 0.5, 2.0)
    assert _red_pixels(normal) == 0
    assert _red_pixels(unusual) == 660 * 660


def test_shown_photo_is_the_area_the_model_checks(tmp_path: Path) -> None:
    path = tmp_path / "wide.png"
    yy, xx = np.mgrid[:600, :900]
    Image.fromarray(np.stack([xx * 255 // 899, yy * 255 // 599, xx * 0 + 90], -1).astype(np.uint8)).save(path)
    shown = demo_app._photo_for_display(path)
    model = np.transpose(demo_app.preprocess_photo(path, image_size=256, crop_size=224).numpy(), (1, 2, 0))
    for row, col in ((0, 0), (0, 1), (1, 0), (1, 1)):
        assert shown[row * -1, col * -1] == pytest.approx(model[row * -1, col * -1], abs=0.02)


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
    picture, card, stats, view, category = demo_app.check_photo_ui("ui_part", photos[0], limit)
    assert picture.size == (660, 660)
    assert category == "ui_part"
    score = view["score"]
    assert score == pytest.approx(expected_score)
    assert f"{expected_score:.3f}" in stats
    assert ("Defect" in card) == (verdict == "DEFECT")

    low = demo_app.redraw_ui(view, "ui_part", "ui_part", score * 0.5, False)
    assert "Defect" in low[1]
    assert _red_pixels(low[0]) > 0
    assert "learned" in low[2]
    high = demo_app.redraw_ui(view, "ui_part", "ui_part", score * 2.0, False)
    assert "OK" in high[1]
    assert _red_pixels(high[0]) == 0
    full = demo_app.redraw_ui(view, "ui_part", "ui_part", score * 0.5, True)
    assert full[1].count("red spot") == 0
    assert "No result yet" in demo_app.redraw_ui(view, "other_part", "ui_part", score, False)[1]
