"""Local Gradio demo for PatchCore MVTec AD and custom-learned defect detection."""

from __future__ import annotations

import html
import json
import time
from pathlib import Path

import gradio as gr
import matplotlib
from matplotlib.colors import LinearSegmentedColormap
matplotlib.use("Agg")
import numpy as np
from PIL import Image, ImageOps

from defect.patchcore import PatchCoreExtractor, compute_heatmap, score_image
from defect.products import (
    BUILTIN_CATEGORIES,
    MIN_PHOTOS,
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


def _analyse(category: str, image_input: str | Path | Image.Image) -> dict[str, object]:
    """Score one photo and keep what is needed to draw it."""
    extractor = _ensure_extractor()
    cat_assets = _ensure_product(category)
    image_tensor = preprocess_photo(image_input, image_size=256, crop_size=224)
    t0 = time.perf_counter()
    heatmap = compute_heatmap(extractor, cat_assets["memory_bank"], image_tensor, sigma=4.0, image_size=224)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "image": image_tensor.numpy(),
        "heatmap": heatmap,
        "score": score_image(heatmap),
        "elapsed_ms": elapsed_ms,
        "vmin": float(cat_assets["vmin"]),
        "vmax": float(cat_assets["vmax"]),
        "learned": float(cat_assets["threshold"]),
    }


def run_inference(
    category: str,
    image_input: str | Path | Image.Image | None,
    threshold: float,
):
    if image_input is None:
        return None, "", "Please upload an image or select an example.", "", None, None
    if not category:
        return None, "", "No product available.", "", None, None

    res = _analyse(category, image_input)
    score = res["score"]
    overlay = _render_overlay(res["image"], res["heatmap"], vmin=res["vmin"], vmax=res["vmax"])
    return (
        overlay,
        f"{score:.6f}",
        _verdict_text(score, float(threshold)),
        f"{res['elapsed_ms']:.2f} ms",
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


PICTURE_SIZE = 660
RED = np.array([0.68, 0.23, 0.15])  # same color as the Defect verdict
# Full heatmap colors, from normal to unusual.
HEATMAP_COLORS = LinearSegmentedColormap.from_list("dusk", ["#0a0a12", "#1a2036", "#5a2a3c", "#c04a2c", "#ffd0a0"])
CARD_COLORS = {"ok": "#4a8a6a", "defect": "#ae3a25", "info": "#d9d9d9"}


def _photo_for_display(image_input: str | Path | Image.Image) -> np.ndarray:
    """Return the same resized and cropped area the model sees, only larger, as HWC in [0, 1]."""
    photo = Image.open(image_input) if isinstance(image_input, (str, Path)) else image_input
    photo = ImageOps.exif_transpose(photo).convert("RGB")
    full = round(PICTURE_SIZE * 256 / 224)
    photo = photo.resize((full, full), Image.Resampling.BILINEAR)
    edge = (full - PICTURE_SIZE) // 2
    return np.asarray(photo.crop((edge, edge, edge + PICTURE_SIZE, edge + PICTURE_SIZE)), dtype=np.float32) / 255.0


def _render_spot(photo: np.ndarray, heatmap: np.ndarray, threshold: float) -> Image.Image:
    """Return a grey photo where only areas above the limit are red. No red means OK."""
    grey = (photo @ np.array([0.299, 0.587, 0.114]))[..., None] * 0.6 * np.ones(3)
    peak = float(heatmap.max())
    if _verdict_text(peak, threshold) == "DEFECT":
        size = photo.shape[0]
        big = np.asarray(Image.fromarray(heatmap.astype(np.float32)).resize((size, size), Image.Resampling.BILINEAR))
        strength = np.clip((big - threshold) / (peak - threshold), 0.0, 1.0)
        alpha = np.where(big > threshold, 0.25 + 0.6 * np.sqrt(strength), 0.0)
        # Keep a score just above the limit visible by marking its highest point.
        row, col = np.unravel_index(int(heatmap.argmax()), heatmap.shape)
        scale = size / heatmap.shape[0]
        yy, xx = np.ogrid[:size, :size]
        near_peak = (yy - (row + 0.5) * scale) ** 2 + (xx - (col + 0.5) * scale) ** 2 <= 14**2
        alpha = np.where(near_peak, np.maximum(alpha, 0.75), alpha)[..., None]
        grey = grey * (1.0 - alpha) + RED * alpha
    return Image.fromarray((grey.clip(0.0, 1.0) * 255.0).astype(np.uint8))


def _render_full_heatmap(photo: np.ndarray, heatmap: np.ndarray, vmin: float, vmax: float) -> Image.Image:
    """Return a grey photo with the whole heatmap on top, using the product's fixed scale."""
    size = photo.shape[0]
    big = np.asarray(Image.fromarray(heatmap.astype(np.float32)).resize((size, size), Image.Resampling.BILINEAR))
    norm = np.clip((big - vmin) / (vmax - vmin if vmax > vmin else 1.0), 0.0, 1.0)
    grey = (photo @ np.array([0.299, 0.587, 0.114]))[..., None]
    blended = 0.35 * grey + 0.65 * HEATMAP_COLORS(norm)[..., :3]
    return Image.fromarray((blended.clip(0.0, 1.0) * 255.0).astype(np.uint8))


def _card(kind: str, title: str, text: str, extra: str = "") -> str:
    """Return a verdict block. `title` and `text` are escaped; `extra` must be trusted HTML."""
    return (
        f'<div role="status" class="verdict" style="--accent:{CARD_COLORS[kind]}">'
        f'<div><div class="verdict-word{" small" if kind == "info" or len(title) > 7 else ""}">{html.escape(title)}</div>'
        f'<div class="verdict-text">{html.escape(text)}</div></div>{extra}</div>'
    )


def result_card(score: float | None, threshold: float, full_heatmap: bool = False) -> str:
    """Return the verdict block. The verdict itself always comes from _verdict_text."""
    if score is None:
        return _card("info", "No result yet", "Add a photo, then click Check photo.")
    top = max(2.0 * threshold, 1.05 * score, 1e-9)
    bar = (
        f'<div class="bar"><div class="bar-fill" style="width:{100.0 * score / top:.1f}%"></div>'
        f'<div class="bar-limit" style="left:{100.0 * threshold / top:.1f}%"></div></div>'
    )
    if _verdict_text(score, threshold) == "DEFECT":
        where = "The brightest area shows where." if full_heatmap else "The red spot shows where."
        return _card("defect", "Defect", f"Looks different from the good photos. {where}", bar)
    return _card("ok", "OK", "Looks like the good photos.", bar)


def stats_html(score: float | None, threshold: float | None, learned: float | None, elapsed_ms: float | None) -> str:
    moved = score is not None and abs(threshold - learned) > 1e-6
    limit_label = f"Limit (learned: {learned:.3f})" if moved else "Limit"
    cells = (
        ("-" if score is None else f"{score:.3f}", "Score"),
        ("-" if score is None else f"{threshold:.3f}", limit_label),
        ("-" if score is None else f"{elapsed_ms:.0f} ms", "Time"),
    )
    return '<div class="stats">' + "".join(
        f'<div><div class="stat-value">{value}</div><div class="stat-label">{label}</div></div>' for value, label in cells
    ) + "</div>"


def _blank(card: str | None = None):
    return None, card or result_card(None, 0.0), stats_html(None, None, None, None), None, None


def _draw(view: dict[str, object], threshold: float, full_heatmap: bool):
    """Draw picture, verdict and numbers from one saved analysis and the current limit."""
    threshold = float(threshold)
    if full_heatmap:
        picture = _render_full_heatmap(view["photo"], view["heatmap"], view["vmin"], view["vmax"])
    else:
        picture = _render_spot(view["photo"], view["heatmap"], threshold)
    return (
        picture,
        result_card(view["score"], threshold, full_heatmap),
        stats_html(view["score"], threshold, view["learned"], view["elapsed_ms"]),
    )


def check_photo_ui(category: str, image_input, threshold: float, full_heatmap: bool = False):
    """Check one photo and return everything shown on screen."""
    if not category:
        return _blank(_card("info", "No product yet", "Teach the app one in the Add a product tab."))
    if image_input is None:
        return _blank(_card("info", "No photo yet", "Add a photo, then click Check photo."))
    try:
        view = _analyse(category, image_input)
        view["photo"] = _photo_for_display(image_input)
    except Exception as exc:
        return _blank(_card("info", "Could not check this photo", str(exc)))
    return *_draw(view, threshold, full_heatmap), view, category


def redraw_ui(view, last_category, category, threshold: float, full_heatmap: bool):
    """Redraw the last result after the limit or the picture style changes."""
    if view is None or last_category != category:
        return _blank()[:3]
    return _draw(view, threshold, full_heatmap)


def change_product_ui(category: str | None):
    slider, *_ = on_category_change(category)
    return slider, *_blank()


def photo_count_text(files: list[str] | None) -> str:
    n = len(files or [])
    if n == 0:
        return f"No photos yet. Add at least {MIN_PHOTOS}."
    if n < MIN_PHOTOS:
        return f"**{n} photos.** Add at least {MIN_PHOTOS - n} more."
    return f"**{n} photos.** Ready to learn."


def learn_ui(name: str, files: list[str] | None, changed_copies: bool, progress=gr.Progress()):
    message, update = add_product_handler(name, files, changed_copies, progress)
    if message.startswith("Error: "):
        return _card("defect", "Could not learn this product", message.removeprefix("Error: ")), update
    text = f"Learned from {len(files)} photos. Open Check a photo to try it."
    return _card("ok", f"{name.strip()} is ready", text), update


CSS = """
:root, .dark {
  --body-background-fill: #000; --background-fill-primary: #000; --background-fill-secondary: #161616;
  --block-background-fill: #161616; --block-label-background-fill: #000; --block-border-width: 0px;
  --block-border-color: #161616; --border-color-primary: #3d3d3d; --panel-background-fill: #161616;
  --input-background-fill: #161616; --input-background-fill-focus: #161616; --input-border-color: #161616;
  --checkbox-background-color: #000; --checkbox-background-color-selected: #d9d9d9; --checkbox-border-color: #8c8c8c;
  --checkbox-border-color-selected: #d9d9d9; --checkbox-label-background-fill: #161616;
  --body-text-color: #d9d9d9; --body-text-color-subdued: #b8b8b8; --block-label-text-color: #d9d9d9;
  --block-title-text-color: #b8b8b8; --block-info-text-color: #b8b8b8; --input-placeholder-color: #8c8c8c;
  --button-primary-background-fill: #d9d9d9; --button-primary-background-fill-hover: #b5b5b5;
  --button-primary-text-color: #000; --button-primary-text-color-hover: #000; --button-primary-border-color: #d9d9d9;
  --slider-color: #d9d9d9; --color-accent: #d9d9d9; --color-accent-soft: #2b2b2b; --loader-color: #d9d9d9;
  --link-text-color: #d9d9d9; --shadow-drop: none; --block-shadow: none; --shadow-spread: 0px;
}
body, gradio-app, .gradio-container { background: #000 !important; color-scheme: dark; }
.html-container, .block:has(> .html-container), .block:has(.verdict), .block:has(.stats) { padding: 0 !important; }
.gradio-container, .gradio-container * { border-radius: 0 !important; }
.gradio-container { max-width: 1480px !important; }
.gradio-container :focus-visible { outline: 3px solid #d9d9d9 !important; outline-offset: 2px; }
#title { height: 52px; margin-bottom: -68px; width: fit-content; z-index: 2; }
#title h1 { margin: 0; font-size: 24px; line-height: 52px; font-weight: 800; color: #d9d9d9; }
#tabs > .tab-wrapper { height: 52px; margin-bottom: 12px; }
#tabs .tab-container { justify-content: flex-end; height: 52px; }
#tabs .tab-container::after { display: none; }
#tabs button[role=tab] { height: 52px; padding: 0 24px; font-size: 16px; font-weight: 700; color: #b8b8b8; }
#tabs button[role=tab][aria-selected=true] { background: #d9d9d9; color: #000; }
#tabs button[role=tab]::after { display: none; }
.verdict { min-height: 250px; height: 100%; box-sizing: border-box; padding: 28px 32px 32px; display: flex;
  flex-direction: column; justify-content: space-between; gap: 20px; background: #161616; }
.verdict-word { font-size: 104px; line-height: .95; font-weight: 800; letter-spacing: -4px; color: var(--accent); margin-left: -4px; }
.verdict-word.small { font-size: 44px; line-height: 1.05; letter-spacing: -1px; margin-left: 0; overflow-wrap: anywhere; }
.verdict-text { font-size: 19px; line-height: 1.4; font-weight: 500; margin-top: 10px; color: #c4c4c4; }
.bar { position: relative; height: 24px; background: #333; }
.bar-fill { height: 24px; background: var(--accent); }
.bar-limit { position: absolute; top: -8px; width: 6px; height: 40px; background: #d9d9d9; margin-left: -3px; }
.stats { display: flex; background: #161616; min-height: 104px; align-items: center; }
.stats > div { flex: 1 1 0; min-width: 0; padding: 12px 24px; }
.stat-value { font-size: 32px; line-height: 1.2; font-weight: 800; letter-spacing: -.5px; color: #d9d9d9; }
.stat-label { font-size: 15px; color: #b8b8b8; }
#check-btn, #learn-btn { min-height: 84px; font-size: 21px; font-weight: 800; }
#product-dd { min-height: 84px; }
#product-dd input { font-size: 19px; font-weight: 700; }
input[type=checkbox]:checked { background: #d9d9d9 linear-gradient(#000, #000) center / 8px 8px no-repeat !important; }
#photo-in img, #picture-out img { object-fit: contain; }
/* Retro machine details */
.verdict { background: radial-gradient(circle at 14px 14px, #555555 0 4px, transparent 5px),
  radial-gradient(circle at calc(100% - 14px) 14px, #555555 0 4px, transparent 5px),
  radial-gradient(circle at 14px calc(100% - 14px), #555555 0 4px, transparent 5px),
  radial-gradient(circle at calc(100% - 14px) calc(100% - 14px), #555555 0 4px, transparent 5px), #161616; }
.verdict-word, .stat-value { font-family: var(--font-mono); }
.verdict-word { font-size: 132px; line-height: .85; letter-spacing: 0; margin-left: 0; text-transform: uppercase; }
.verdict-word.small { font-size: 56px; line-height: 1; letter-spacing: 0; }
.stat-value { font-size: 46px; line-height: 1; letter-spacing: 0; }
.stats > div + div { border-left: 2px solid #000; }
#check-btn, #learn-btn { box-shadow: inset 0 -8px 0 #8c8c8c !important; }
#check-btn:active, #learn-btn:active { box-shadow: inset 0 6px 0 #8c8c8c !important; }

@media (max-width: 760px) { #title { margin-bottom: 0; } #tabs .tab-container { justify-content: flex-start; } .verdict-word { font-size: 96px; } .verdict { min-height: 200px; } }
"""

LAUNCH_KWARGS = {
    "theme": gr.themes.Base(
        font=[gr.themes.GoogleFont("Archivo", weights=(400, 500, 600, 700, 800)), "Arial", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("Saira Extra Condensed", weights=(600, 800)), "Arial Narrow", "sans-serif"],
    ),
    "css": CSS,
    "js": "() => document.body.classList.add('dark')",
}


def build_demo() -> gr.Blocks:
    products = available_products()
    default_cat = products[-1] if products else None  # learned products come last
    if default_cat is not None:
        assets = _ensure_product(default_cat)
        default_thresh = float(assets["threshold"])
        default_max = max(default_thresh * 3.0, float(assets["vmax"]))
    else:
        default_thresh = 1.0
        default_max = 3.0
    examples = _build_examples(products)

    with gr.Blocks(title="Defect Detector", analytics_enabled=False, fill_width=True) as demo:
        gr.HTML("<h1>Defect Detector</h1>", elem_id="title", padding=False)

        with gr.Tabs(elem_id="tabs"):
            with gr.Tab("Check a photo"):
                view_state = gr.State(None)
                last_category_state = gr.State(None)

                with gr.Row(equal_height=True):
                    image_in = gr.Image(type="filepath", label="Your photo", height=400, elem_id="photo-in")
                    picture_out = gr.Image(
                        type="pil",
                        label="What looks different",
                        height=400,
                        interactive=False,
                        elem_id="picture-out",
                        buttons=["fullscreen", "download"],
                    )

                with gr.Row(equal_height=True):
                    with gr.Column():
                        result_out = gr.HTML(result_card(None, 0.0), padding=False, elem_id="verdict-out")
                    with gr.Column():
                        stats_out = gr.HTML(stats_html(None, None, None, None), padding=False)
                        with gr.Row():
                            category_dd = gr.Dropdown(
                                choices=products, value=default_cat, label="Product", elem_id="product-dd", min_width=200
                            )
                            run_btn = gr.Button("Check photo", variant="primary", elem_id="check-btn", min_width=200)
                        full_cb = gr.Checkbox(value=False, label="Show the full heatmap (blue is normal, red is unusual)")

                with gr.Accordion("Sensitivity", open=False):
                    threshold_slider = gr.Slider(
                        minimum=0.0,
                        maximum=default_max,
                        value=default_thresh,
                        step=1e-8,
                        label="Limit",
                        info="Lower finds more defects but gives more false alarms. Choosing the product again resets it.",
                    )

                if examples:
                    with gr.Accordion("Example photos", open=False):
                        gr.Examples(examples=examples, inputs=[category_dd, image_in], label="MVTec AD test set")

                gr.Markdown("Use the same angle, distance, light and background as the photos the app learned from.")

                shown = [picture_out, result_out, stats_out]
                result_parts = [*shown, view_state, last_category_state]
                category_dd.change(
                    fn=change_product_ui, inputs=[category_dd], outputs=[threshold_slider, *result_parts]
                )
                image_in.change(fn=lambda: _blank(), inputs=None, outputs=result_parts)
                run_btn.click(
                    fn=check_photo_ui, inputs=[category_dd, image_in, threshold_slider, full_cb], outputs=result_parts
                )
                redraw_inputs = [view_state, last_category_state, category_dd, threshold_slider, full_cb]
                threshold_slider.input(
                    fn=redraw_ui, inputs=redraw_inputs, outputs=shown, trigger_mode="always_last", show_progress="hidden"
                )
                full_cb.input(fn=redraw_ui, inputs=redraw_inputs, outputs=shown, show_progress="hidden")

            with gr.Tab("Add a product"):
                with gr.Row():
                    with gr.Column(scale=3):
                        new_name = gr.Textbox(
                            label="Product name", placeholder="my_part_01", info="Letters, digits, - and _ only."
                        )
                        new_photos = gr.File(
                            file_count="multiple", file_types=["image"], label="Good photos (no defects)", height=230
                        )
                        photo_count = gr.Markdown(photo_count_text(None))
                        changed_copies_cb = gr.Checkbox(
                            value=False,
                            label="Handle small light and angle changes (slower)",
                            info=(
                                "Also learns from slightly rotated, darker and brighter copies of your photos. "
                                "Takes about 1 minute for 20 photos and 5 minutes for 40."
                            ),
                        )
                        learn_btn = gr.Button("Learn product", variant="primary", elem_id="learn-btn")
                    with gr.Column(scale=2):
                        learn_status = gr.HTML(
                            _card("info", "Not started", "Add a name and photos, then click Learn product."),
                            padding=False,
                        )
                        gr.Markdown(
                            "### Taking good photos\n"
                            f"- Take at least {MIN_PHOTOS}. About 40 is better.\n"
                            "- Keep the phone fixed in one place.\n"
                            "- Keep the same distance, angle and light.\n"
                            "- Use a plain background and wipe away crumbs and dust.\n"
                            "- Every photo must show a good product. Even one defect can teach the app the wrong thing."
                        )

                new_photos.change(fn=photo_count_text, inputs=[new_photos], outputs=[photo_count])
                learn_btn.click(
                    fn=learn_ui,
                    inputs=[new_name, new_photos, changed_copies_cb],
                    outputs=[learn_status, category_dd],
                )

        demo.load(fn=refresh_products, inputs=None, outputs=[category_dd])

    return demo


if __name__ == "__main__":
    demo_app = build_demo()
    demo_app.launch(server_name="127.0.0.1", share=False, **LAUNCH_KWARGS)
