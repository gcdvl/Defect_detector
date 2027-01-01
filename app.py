"""Local Gradio demo for PatchCore MVTec AD and custom-learned defect detection."""

from __future__ import annotations

import json
import time
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import numpy as np
from PIL import Image

from defect.patchcore import PatchCoreExtractor, compute_heatmap, score_image
from defect.products import (
    BUILTIN_CATEGORIES,
    PRODUCTS_ROOT,
    learn_product,
    list_learned_products,
    load_learned_product,
    preprocess_photo,
)
from scripts.evaluate_patchcore import load_memory_bank

DATA_ROOT = Path("data/mvtec")
V1_OUT_ROOT = Path("outputs/patchcore")
V1_RES_ROOT = Path("results/patchcore")
V2_OUT_ROOT = Path("outputs/patchcore_v2/input224")
V2_RES_ROOT = Path("results/patchcore_v2/input224")


def _builtin_paths(category: str) -> tuple[Path, Path]:
    if category in ("screw", "grid"):
        return V2_OUT_ROOT / category, V2_RES_ROOT / f"{category}.json"
    return V1_OUT_ROOT / category, V1_RES_ROOT / f"{category}.json"


def _builtin_available(category: str) -> bool:
    out_dir, res_path = _builtin_paths(category)
    return (
        (out_dir / "memory_bank.pt").is_file()
        and (out_dir / "heatmaps.npy").is_file()
        and res_path.is_file()
    )


def _load_builtin_assets(category: str) -> dict[str, object]:
    out_dir, res_path = _builtin_paths(category)
    if not res_path.is_file():
        raise FileNotFoundError(f"Missing PatchCore results JSON: {res_path}")
    with res_path.open("r", encoding="utf-8") as f:
        res_data = json.load(f)
    threshold = float(res_data["deployable_threshold"]["threshold"])

    bank_path = out_dir / "memory_bank.pt"
    heatmaps_path = out_dir / "heatmaps.npy"
    if not heatmaps_path.is_file():
        raise FileNotFoundError(f"Missing PatchCore heatmaps: {heatmaps_path}")
    heatmaps = np.load(heatmaps_path)
    vmin = float(heatmaps.min())
    vmax = float(heatmaps.max())

    import torch

    memory_bank = load_memory_bank(bank_path, resize=256, crop=224, device=torch.device("cpu"))
    return {
        "threshold": threshold,
        "memory_bank": memory_bank,
        "vmin": vmin,
        "vmax": vmax,
    }


def available_products() -> list[str]:
    builtins = [c for c in BUILTIN_CATEGORIES if _builtin_available(c)]
    learned = list_learned_products(PRODUCTS_ROOT)
    return builtins + learned


def _get_product_assets(product: str) -> dict[str, object]:
    if product in BUILTIN_CATEGORIES:
        return _load_builtin_assets(product)
    return load_learned_product(product, products_root=PRODUCTS_ROOT)


def _build_examples(products: list[str]) -> list[list[object]]:
    examples: list[list[object]] = []
    for category in products:
        if category not in BUILTIN_CATEGORIES:
            continue
        test_dir = DATA_ROOT / category / "test"
        if not test_dir.is_dir():
            continue
        good_dir = test_dir / "good"
        if good_dir.is_dir():
            good_imgs = sorted(p for p in good_dir.iterdir() if p.is_file())
            if good_imgs:
                examples.append([category, str(good_imgs[0])])
        defect_dirs = sorted(d for d in test_dir.iterdir() if d.is_dir() and d.name != "good")
        for d_dir in defect_dirs[:1]:
            defect_imgs = sorted(p for p in d_dir.iterdir() if p.is_file())
            if defect_imgs:
                examples.append([category, str(defect_imgs[0])])
    return examples


def _render_overlay(
    image_chw: np.ndarray,
    heatmap: np.ndarray,
    vmin: float,
    vmax: float,
) -> Image.Image:
    img_hwc = np.transpose(image_chw, (1, 2, 0)).clip(0.0, 1.0)
    denom = vmax - vmin if vmax > vmin else 1.0
    norm = np.clip((heatmap - vmin) / denom, 0.0, 1.0)
    colored = matplotlib.colormaps["jet"](norm)[..., :3]
    blended = (0.5 * img_hwc + 0.5 * colored).clip(0.0, 1.0)
    return Image.fromarray((blended * 255.0).astype(np.uint8))


def _verdict_text(score: float, threshold: float) -> str:
    return "DEFECT" if score > threshold else "OK"


_EXTRACTOR: PatchCoreExtractor | None = None
_ASSETS: dict[str, dict[str, object]] = {}


def _ensure_extractor() -> PatchCoreExtractor:
    global _EXTRACTOR
    if _EXTRACTOR is None:
        _EXTRACTOR = PatchCoreExtractor(pretrained=True).to("cpu")
        _EXTRACTOR.eval()
    return _EXTRACTOR


def _ensure_product(product: str) -> dict[str, object]:
    if product not in _ASSETS:
        _ASSETS[product] = _get_product_assets(product)
    return _ASSETS[product]


def run_inference(
    category: str,
    image_input: str | Path | Image.Image | None,
    threshold: float,
):
    if image_input is None:
        return None, "", "Please upload an image or select an example.", "", None, None
    if not category:
        return None, "", "No product available.", "", None, None

    extractor = _ensure_extractor()
    cat_assets = _ensure_product(category)

    image_tensor = preprocess_photo(image_input, image_size=256, crop_size=224)
    t0 = time.perf_counter()
    heatmap = compute_heatmap(extractor, cat_assets["memory_bank"], image_tensor, sigma=4.0, image_size=224)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    score = score_image(heatmap)

    overlay = _render_overlay(
        image_tensor.numpy(),
        heatmap,
        vmin=float(cat_assets["vmin"]),
        vmax=float(cat_assets["vmax"]),
    )
    verdict = _verdict_text(score, float(threshold))
    return (
        overlay,
        f"{score:.6f}",
        verdict,
        f"{elapsed_ms:.2f} ms",
        score,
        category,
    )


def on_category_change(category: str | None):
    if not category:
        return gr.update(), None, "", "", "", None, None
    cat_assets = _ensure_product(category)
    thresh = float(cat_assets["threshold"])
    slider_max = max(thresh * 3.0, float(cat_assets["vmax"]))
    slider_update = gr.update(minimum=0.0, maximum=slider_max, value=thresh, step=1e-8)
    return slider_update, None, "", "", "", None, None


def clear_outputs():
    return None, "", "", "", None, None


def update_verdict(
    last_score: float | None,
    last_category: str | None,
    category: str,
    threshold: float,
) -> str:
    if last_score is None or last_category != category:
        return ""
    return _verdict_text(float(last_score), float(threshold))


def add_product_handler(
    name: str,
    files: list[str] | None,
    changed_copies: bool = False,
    progress=gr.Progress(),
):
    if not files:
        return "Error: please upload at least 20 defect-free photos.", gr.update()

    try:
        extractor = _ensure_extractor()
        meta = learn_product(
            name.strip(),
            files,
            products_root=PRODUCTS_ROOT,
            extractor=extractor,
            progress_cb=lambda frac, desc: progress(frac, desc=desc),
            changed_copies=bool(changed_copies),
        )
        _ASSETS.pop(meta["name"], None)
        products = available_products()
        msg = (
            f"Learned product '{meta['name']}' from {meta['photo_count']} photos. "
            f"Deployable threshold: {meta['threshold']:.6f}"
        )
        if changed_copies:
            msg += " Learned with changed copies."
        return msg, gr.update(choices=products, value=meta["name"])
    except Exception as exc:
        return f"Error: {exc}", gr.update()


def refresh_products():
    return gr.update(choices=available_products())


def build_demo() -> gr.Blocks:
    products = available_products()
    default_cat = products[0] if products else None
    if default_cat is not None:
        assets = _ensure_product(default_cat)
        default_thresh = float(assets["threshold"])
        default_max = max(default_thresh * 3.0, float(assets["vmax"]))
    else:
        default_thresh = 1.0
        default_max = 3.0
    examples = _build_examples(products)

    with gr.Blocks(title="PatchCore Defect Detector", analytics_enabled=False) as demo:
        gr.Markdown("# PatchCore Defect Detector")

        with gr.Tabs():
            with gr.Tab("Check a photo"):
                gr.Markdown(
                    "**Note:** This demo works only for images similar to the selected product. "
                    "Moving the threshold slider updates only the live verdict and does not change the reported results."
                )

                last_score_state = gr.State(None)
                last_category_state = gr.State(None)

                with gr.Row():
                    with gr.Column():
                        category_dd = gr.Dropdown(
                            choices=products,
                            value=default_cat,
                            label="Product",
                        )
                        image_in = gr.Image(type="filepath", label="Input Image")
                        threshold_slider = gr.Slider(
                            minimum=0.0,
                            maximum=default_max,
                            value=default_thresh,
                            step=1e-8,
                            label="Threshold (lower = more sensitive)",
                        )
                        run_btn = gr.Button("Detect Defects", variant="primary")

                    with gr.Column():
                        heatmap_out = gr.Image(type="pil", label="Heatmap Overlay (fixed scale per product)")
                        score_out = gr.Textbox(label="Anomaly Score", interactive=False)
                        verdict_out = gr.Textbox(label="Verdict (score > threshold)", interactive=False)
                        time_out = gr.Textbox(label="Inference Time", interactive=False)

                if examples:
                    gr.Examples(
                        examples=examples,
                        inputs=[category_dd, image_in],
                        label="Examples (MVTec AD test set)",
                    )

                category_dd.change(
                    fn=on_category_change,
                    inputs=[category_dd],
                    outputs=[
                        threshold_slider,
                        heatmap_out,
                        score_out,
                        verdict_out,
                        time_out,
                        last_score_state,
                        last_category_state,
                    ],
                )
                image_in.change(
                    fn=clear_outputs,
                    inputs=None,
                    outputs=[
                        heatmap_out,
                        score_out,
                        verdict_out,
                        time_out,
                        last_score_state,
                        last_category_state,
                    ],
                )
                run_btn.click(
                    fn=run_inference,
                    inputs=[category_dd, image_in, threshold_slider],
                    outputs=[
                        heatmap_out,
                        score_out,
                        verdict_out,
                        time_out,
                        last_score_state,
                        last_category_state,
                    ],
                )
                threshold_slider.input(
                    fn=update_verdict,
                    inputs=[last_score_state, last_category_state, category_dd, threshold_slider],
                    outputs=[verdict_out],
                )

            with gr.Tab("Add a product"):
                gr.Markdown(
                    "**Photo tips:** Fix the phone in one place. Keep the same angle, distance, light and a clean, plain background. "
                    "Wipe away crumbs and dust. Every learning photo must be defect-free (minimum 20, about 40 is better)."
                )
                new_name = gr.Textbox(
                    label="Product Name",
                    placeholder="e.g. my_part_01 (letters, digits, - and _ only)",
                )
                new_photos = gr.File(
                    file_count="multiple",
                    file_types=["image"],
                    label="Good (defect-free) photos (minimum 20)",
                )
                changed_copies_cb = gr.Checkbox(
                    value=False,
                    label="Handle small light and angle changes (slower)",
                    info=(
                        "Also learns from slightly rotated, darker and brighter copies of your photos. "
                        "Takes about 1 minute for 20 photos and 5 minutes for 40."
                    ),
                )
                learn_btn = gr.Button("Learn", variant="primary")
                learn_status = gr.Textbox(label="Status", interactive=False)

                learn_btn.click(
                    fn=add_product_handler,
                    inputs=[new_name, new_photos, changed_copies_cb],
                    outputs=[learn_status, category_dd],
                )

        demo.load(fn=refresh_products, inputs=None, outputs=[category_dd])

    return demo


if __name__ == "__main__":
    demo_app = build_demo()
    demo_app.launch(server_name="127.0.0.1", share=False)
