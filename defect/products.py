"""Learn and load custom PatchCore products from defect-free photos."""
from __future__ import annotations
import hashlib
import json
import os
import random
import re
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Sequence
import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from defect.data import MVTecDataset, Sample
from defect.metrics import deployable_threshold
from defect.patchcore import PatchCoreExtractor, greedy_coreset, predict_anomaly
from defect.robust import COPY_SETS, learn_bank, load_resized, threshold_from
from scripts.evaluate_patchcore import load_memory_bank
BUILTIN_CATEGORIES = ("bottle", "carpet", "transistor", "screw", "grid")
PRODUCTS_ROOT = Path("outputs/products")
NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")
MIN_PHOTOS = 20
N_FOLDS = 5
SEED = 42
CORESET_RATIO = 0.1
RESIZE_SIZE = 256
CROP_SIZE = 224
RESERVED_NAMES = {"con", "prn", "aux", "nul"} | {f"{p}{i}" for p in ("com", "lpt") for i in range(1, 10)}
def validate_product_name(name: str, products_root: Path = PRODUCTS_ROOT) -> str:
    """Validate a custom product name and ensure it does not collide with built-in or existing products."""
    if not name or not NAME_RE.fullmatch(name):
        raise ValueError(
            "Product name must be non-empty and contain only letters, digits, '-' and '_'."
        )
    if name.lower() in BUILTIN_CATEGORIES or name.lower() in RESERVED_NAMES:
        raise ValueError(f"Product name '{name}' is reserved. Choose another name.")
    if (products_root / name).exists():
        raise ValueError(f"Product '{name}' already exists.")
    return name
def preprocess_photo(
    photo: str | Path | Image.Image,
    image_size: int = RESIZE_SIZE,
    crop_size: int = CROP_SIZE,
) -> torch.Tensor:
    """Apply EXIF orientation fix, convert to RGB, and preprocess via MVTecDataset (256->224)."""
    with tempfile.NamedTemporaryFile(suffix=".bmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        if isinstance(photo, Image.Image):
            transposed = ImageOps.exif_transpose(photo).convert("RGB")
            transposed.save(tmp_path)
        else:
            src_path = Path(photo)
            if not src_path.is_file():
                raise FileNotFoundError(f"Missing photo file: {src_path}")
            with Image.open(src_path) as img:
                transposed = ImageOps.exif_transpose(img).convert("RGB")
                transposed.save(tmp_path)
        ds = MVTecDataset(
            [Sample(path=tmp_path, label=0, defect_type="good", mask_path=None)],
            image_size=image_size,
            crop_size=crop_size,
        )
        return ds[0]["image"]
    finally:
        tmp_path.unlink(missing_ok=True)
def learn_product(
    name: str,
    photo_paths: Sequence[str | Path],
    *,
    products_root: Path = PRODUCTS_ROOT,
    extractor: PatchCoreExtractor | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
    changed_copies: bool = False,
) -> dict[str, object]:
    """Learn a new PatchCore product from >=20 good photos using 5-fold CV (seed 42)."""
    validate_product_name(name, products_root=products_root)
    paths = [Path(p) for p in photo_paths]
    if len(paths) < MIN_PHOTOS:
        raise ValueError(f"At least {MIN_PHOTOS} good photos are required, got {len(paths)}.")
    products_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = products_root / f".tmp_{name}_{os.getpid()}"
    target_dir = products_root / name
    try:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        if extractor is None:
            extractor = PatchCoreExtractor(pretrained=True).to("cpu")
        extractor.eval()

        n_photos = len(paths)

        if changed_copies:
            seen: set[str] = set()
            images256: list[Image.Image] = []
            for idx, p in enumerate(paths):
                if progress_cb is not None:
                    progress_cb(0.02 + 0.08 * (idx / n_photos), f"Loading photo ({idx + 1}/{n_photos})...")
                if not p.is_file():
                    raise FileNotFoundError(f"Missing photo file: {p}")
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                if digest in seen:
                    raise ValueError(f"'{p.name}' is a duplicate photo. Remove it and try again.")
                seen.add(digest)
                try:
                    images256.append(load_resized(p))
                except UnidentifiedImageError as exc:
                    raise ValueError(f"Cannot read '{p.name}'. Please use JPG or PNG photos.") from exc

            result = learn_bank(
                images256,
                extractor,
                bank_copies=COPY_SETS["mild"],
                score_copies={"mild": COPY_SETS["mild"]},
                progress_cb=progress_cb,
            )
            threshold = threshold_from(result, "mild")
            vmin = float(result.heat_min)
            vmax = float(2.0 * threshold)
            final_bank = result.bank
            meta: dict[str, object] = {
                "name": name,
                "threshold": threshold,
                "photo_count": n_photos,
                "vmin": vmin,
                "vmax": vmax,
                "resize": RESIZE_SIZE,
                "crop": CROP_SIZE,
                "changed_copies": True,
            }
        else:
            tensors: list[torch.Tensor] = []
            per_image_patches: list[torch.Tensor] = []
            seen = set()
            for idx, p in enumerate(paths):
                if progress_cb is not None:
                    progress_cb(0.05 + 0.35 * (idx / n_photos), f"Extracting features ({idx + 1}/{n_photos})...")
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                if digest in seen:
                    raise ValueError(f"'{p.name}' is a duplicate photo. Remove it and try again.")
                seen.add(digest)
                try:
                    t = preprocess_photo(p, image_size=RESIZE_SIZE, crop_size=CROP_SIZE)
                except UnidentifiedImageError as exc:
                    raise ValueError(f"Cannot read '{p.name}'. Please use JPG or PNG photos.") from exc
                tensors.append(t)
                with torch.no_grad():
                    feat_map = extractor(t.unsqueeze(0))  # (1, 384, 28, 28)
                    _, c, h_p, w_p = feat_map.shape
                    patches = feat_map.squeeze(0).permute(1, 2, 0).reshape(h_p * w_p, c).cpu()
                    per_image_patches.append(patches)
            # 5-fold cross-validation (seed 42) for threshold and heatmap vmin
            indices = list(range(n_photos))
            random.Random(SEED).shuffle(indices)
            folds = [indices[i::N_FOLDS] for i in range(N_FOLDS)]
            val_scores: list[float] = []
            fold_mins: list[float] = []
            for f_idx, val_indices in enumerate(folds):
                if progress_cb is not None:
                    progress_cb(0.40 + 0.45 * (f_idx / N_FOLDS), f"Cross-validation fold {f_idx + 1}/{N_FOLDS}...")
                val_set = set(val_indices)
                train_patches = torch.cat(
                    [per_image_patches[i] for i in range(n_photos) if i not in val_set],
                    dim=0,
                )
                fold_bank = greedy_coreset(train_patches, ratio=CORESET_RATIO, seed=SEED)
                for vi in val_indices:
                    heatmap, score = predict_anomaly(
                        extractor,
                        fold_bank,
                        tensors[vi],
                        sigma=4.0,
                        image_size=CROP_SIZE,
                    )
                    val_scores.append(score)
                    fold_mins.append(float(np.min(heatmap)))
            threshold = deployable_threshold(val_scores)
            vmin = float(min(fold_mins))
            vmax = float(2.0 * threshold)
            if progress_cb is not None:
                progress_cb(0.88, "Building final memory bank...")
            all_patches = torch.cat(per_image_patches, dim=0)
            final_bank = greedy_coreset(all_patches, ratio=CORESET_RATIO, seed=SEED)
            meta = {
                "name": name,
                "threshold": threshold,
                "photo_count": n_photos,
                "vmin": vmin,
                "vmax": vmax,
                "resize": RESIZE_SIZE,
                "crop": CROP_SIZE,
            }

        bank_path = tmp_dir / "memory_bank.pt"
        meta_path = tmp_dir / "meta.json"
        torch.save(
            {"memory_bank": final_bank, "resize": RESIZE_SIZE, "crop": CROP_SIZE},
            bank_path,
        )
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        if target_dir.exists():
            raise ValueError(f"Product '{name}' already exists.")
        tmp_dir.rename(target_dir)
        if progress_cb is not None:
            progress_cb(1.0, "Done.")
        return meta
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
def list_learned_products(products_root: Path = PRODUCTS_ROOT) -> list[str]:
    """Return sorted names of valid learned products under outputs/products/."""
    if not products_root.is_dir():
        return []
    names: list[str] = []
    for d in sorted(products_root.iterdir()):
        if not d.is_dir() or d.name.startswith(".tmp_"):
            continue
        if (d / "memory_bank.pt").is_file() and (d / "meta.json").is_file():
            names.append(d.name)
    return names
def load_learned_product(name: str, products_root: Path = PRODUCTS_ROOT) -> dict[str, object]:
    """Load a learned product's memory bank, threshold, and color scale."""
    prod_dir = products_root / name
    meta_path = prod_dir / "meta.json"
    bank_path = prod_dir / "memory_bank.pt"
    if not meta_path.is_file() or not bank_path.is_file():
        raise FileNotFoundError(f"Missing learned product files for '{name}' in {prod_dir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    memory_bank = load_memory_bank(
        bank_path,
        resize=RESIZE_SIZE,
        crop=CROP_SIZE,
        device=torch.device("cpu"),
    )
    return {
        "threshold": float(meta["threshold"]),
        "memory_bank": memory_bank,
        "vmin": float(meta["vmin"]),
        "vmax": float(meta["vmax"]),
        "photo_count": int(meta["photo_count"]),
    }
