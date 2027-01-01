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
