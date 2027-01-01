"""Unit tests for custom product learning and EXIF/RGB preprocessing in defect.products."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from PIL import Image
from defect.patchcore import PatchCoreExtractor, compute_heatmap, score_image
from defect.products import (
    learn_product,
    list_learned_products,
    load_learned_product,
    preprocess_photo,
)
from defect.robust import COPY_SETS, learn_bank, load_resized, threshold_from
def _save_synthetic_photos(directory: Path, count: int, size: tuple[int, int] = (64, 64)) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    rng = np.random.default_rng(42)
    for i in range(count):
        arr = rng.integers(100, 150, size=(size[0], size[1], 3), dtype=np.uint8)
        p = directory / f"good_{i:02d}.png"
        Image.fromarray(arr).save(p)
        paths.append(p)
    return paths
def test_bad_names_rejected(tmp_path: Path) -> None:
    photos = _save_synthetic_photos(tmp_path / "photos", 20)
    extractor = PatchCoreExtractor(pretrained=False)
    for bad_name in ("", "CON", "abc\n", "bad name", "bad/name", "bad.name", "bottle", "screw", "Carpet"):
        with pytest.raises(ValueError):
            learn_product(bad_name, photos, products_root=tmp_path / "products", extractor=extractor)
def test_too_few_photos_rejected(tmp_path: Path) -> None:
    photos = _save_synthetic_photos(tmp_path / "photos", 19)
    extractor = PatchCoreExtractor(pretrained=False)
    with pytest.raises(ValueError, match="20"):
        learn_product("my_part", photos, products_root=tmp_path / "products", extractor=extractor)
    assert not (tmp_path / "products" / "my_part").exists()
def test_duplicate_name_rejected(tmp_path: Path) -> None:
    photos = _save_synthetic_photos(tmp_path / "photos", 20)
    extractor = PatchCoreExtractor(pretrained=False)
    products_root = tmp_path / "products"
    learn_product("widget_a", photos, products_root=products_root, extractor=extractor)
    with pytest.raises(ValueError, match="already exists"):
        learn_product("widget_a", photos, products_root=products_root, extractor=extractor)
def test_no_half_saved_product_after_error(tmp_path: Path) -> None:
    photos = _save_synthetic_photos(tmp_path / "photos", 19)
    photos.append(tmp_path / "photos" / "does_not_exist.png")
    extractor = PatchCoreExtractor(pretrained=False)
    products_root = tmp_path / "products"
    with pytest.raises(FileNotFoundError):
        learn_product("broken_part", photos, products_root=products_root, extractor=extractor)
    assert not (products_root / "broken_part").exists()
    assert list(products_root.glob(".tmp_*")) == []
def test_exif_rotation_and_rgb_conversion(tmp_path: Path) -> None:
    # Build an asymmetric image: red top half, blue bottom half (upright)
    upright = np.zeros((64, 64, 3), dtype=np.uint8)
    upright[:32, :, 0] = 255
    upright[32:, :, 2] = 255
    upright_path = tmp_path / "upright.png"
    Image.fromarray(upright).save(upright_path)
    # Rotate 90 degrees CW (so upright is 90 CCW from stored) and tag EXIF Orientation=6 (Rotate 90 CW)
    stored = Image.fromarray(upright).rotate(90, expand=True)
    exif = Image.Exif()
    exif[274] = 6  # Orientation: Rotate 90 CW
    rotated_path = tmp_path / "rotated.jpg"
    stored.save(rotated_path, exif=exif, quality=100, subsampling=0)
    t_upright = preprocess_photo(upright_path)
    t_rotated = preprocess_photo(rotated_path)
    assert t_upright.shape == (3, 224, 224)
    assert t_rotated.shape == (3, 224, 224)
    # Top half should remain red (>0.8 in R, <0.2 in B), bottom half blue
    assert t_rotated[0, :80, :].mean().item() > 0.8
    assert t_rotated[2, :80, :].mean().item() < 0.2
    assert t_rotated[2, -80:, :].mean().item() > 0.8
def test_learn_and_check_product(tmp_path: Path) -> None:
    torch.manual_seed(42)
    photos = _save_synthetic_photos(tmp_path / "photos", 20)
    extractor = PatchCoreExtractor(pretrained=False)
    products_root = tmp_path / "products"
    meta = learn_product("custom_part_1", photos, products_root=products_root, extractor=extractor)
    assert meta["name"] == "custom_part_1"
    assert meta["photo_count"] == 20
    assert meta["vmax"] == pytest.approx(2.0 * meta["threshold"])
    assert list_learned_products(products_root) == ["custom_part_1"]
    loaded = load_learned_product("custom_part_1", products_root=products_root)
    assert loaded["threshold"] == pytest.approx(meta["threshold"])
    assert loaded["vmin"] == pytest.approx(meta["vmin"])
    assert loaded["vmax"] == pytest.approx(meta["vmax"])
    test_tensor = preprocess_photo(photos[0])
    heatmap = compute_heatmap(extractor, loaded["memory_bank"], test_tensor, sigma=4.0, image_size=224)
    assert heatmap.shape == (224, 224)
    score = score_image(heatmap)
    assert score >= 0.0


def test_duplicate_photo_rejected(tmp_path: Path) -> None:
    photos = _save_synthetic_photos(tmp_path / "photos", 19)
    photos.append(photos[0])
    products_root = tmp_path / "products"
    with pytest.raises(ValueError, match="duplicate photo"):
        learn_product("dup_part", photos, products_root=products_root, extractor=PatchCoreExtractor(pretrained=False))
    assert list(products_root.iterdir()) == []


def test_unreadable_photo_is_named(tmp_path: Path) -> None:
    photos = _save_synthetic_photos(tmp_path / "photos", 19)
    bad = tmp_path / "photos" / "broken.jpg"
    bad.write_text("not an image")
    products_root = tmp_path / "products"
    with pytest.raises(ValueError, match="broken.jpg"):
        learn_product("bad_part", [*photos, bad], products_root=products_root, extractor=PatchCoreExtractor(pretrained=False))
    assert list(products_root.iterdir()) == []


def test_default_meta_keys_and_changed_copies_matches_learn_bank(tmp_path: Path) -> None:
    photos = _save_synthetic_photos(tmp_path / "photos", 20)
    extractor = PatchCoreExtractor(pretrained=False)
    products_root = tmp_path / "products"

    learn_product("default_part", photos, products_root=products_root, extractor=extractor)
    meta_default = json.loads((products_root / "default_part" / "meta.json").read_text(encoding="utf-8"))
    assert set(meta_default.keys()) == {"name", "threshold", "photo_count", "vmin", "vmax", "resize", "crop"}

    meta_cc = learn_product(
        "cc_part",
        photos,
        products_root=products_root,
        extractor=extractor,
        changed_copies=True,
    )
    assert meta_cc["changed_copies"] is True

    images256 = [load_resized(p) for p in photos]
    direct = learn_bank(
        images256,
        extractor,
        bank_copies=COPY_SETS["mild"],
        score_copies={"mild": COPY_SETS["mild"]},
    )
    expected_thr = threshold_from(direct, "mild")

    loaded = load_learned_product("cc_part", products_root=products_root)
    assert torch.equal(loaded["memory_bank"], direct.bank)
    assert loaded["threshold"] == pytest.approx(expected_thr, abs=1e-7)
    assert loaded["vmin"] == pytest.approx(direct.heat_min, abs=1e-7)
    assert loaded["vmax"] == pytest.approx(2.0 * expected_thr, abs=1e-7)

    test_tensor = preprocess_photo(photos[0])
    heatmap = compute_heatmap(extractor, loaded["memory_bank"], test_tensor, sigma=4.0, image_size=224)
    assert heatmap.shape == (224, 224)
    assert score_image(heatmap) >= 0.0


def test_changed_copies_rejects_bad_inputs_without_leftovers(tmp_path: Path) -> None:
    extractor = PatchCoreExtractor(pretrained=False)
    products_root = tmp_path / "products"

    # 19 photos
    photos19 = _save_synthetic_photos(tmp_path / "p19", 19)
    with pytest.raises(ValueError, match="20"):
        learn_product("too_few", photos19, products_root=products_root, extractor=extractor, changed_copies=True)
    assert not (products_root / "too_few").exists()
    assert list(products_root.glob(".tmp_*")) == []

    # Duplicate photo
    photos_dup = _save_synthetic_photos(tmp_path / "pdup", 19)
    dup_path = tmp_path / "pdup" / "dup.png"
    dup_path.write_bytes(photos_dup[0].read_bytes())
    photos_dup.append(dup_path)
    with pytest.raises(ValueError, match="duplicate"):
        learn_product("dup_part", photos_dup, products_root=products_root, extractor=extractor, changed_copies=True)
    assert not (products_root / "dup_part").exists()
    assert list(products_root.glob(".tmp_*")) == []

    # Unreadable photo
    photos_bad = _save_synthetic_photos(tmp_path / "pbad", 19)
    bad_path = tmp_path / "pbad" / "not_an_image.jpg"
    bad_path.write_text("not image bytes", encoding="utf-8")
    photos_bad.append(bad_path)
    with pytest.raises(ValueError, match="Cannot read"):
        learn_product("bad_img", photos_bad, products_root=products_root, extractor=extractor, changed_copies=True)
    assert not (products_root / "bad_img").exists()
    assert list(products_root.glob(".tmp_*")) == []
