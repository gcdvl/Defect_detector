"""Local Gradio demo for PatchCore MVTec AD and custom-learned defect detection."""

from __future__ import annotations

import html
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


CARD_COLORS = {"ok": "#15803d", "defect": "#b91c1c", "info": "#475569"}


def _card(kind: str, title: str, text: str, extra: str = "") -> str:
    """Return a colored card. `title` and `text` are escaped; `extra` must be trusted HTML."""
    return (
        f'<div role="status" style="background:{CARD_COLORS[kind]};color:#fff;border-radius:10px;'
        f'padding:14px 18px;min-height:118px;box-sizing:border-box">'
        f'<div style="font-size:26px;font-weight:700;line-height:1.25;color:#fff">{html.escape(title)}</div>'
        f'<div style="font-size:15px;margin-top:2px;color:#fff">{html.escape(text)}</div>{extra}</div>'
    )


def result_card(score: float | None, threshold: float, learned: float | None, elapsed: str = "") -> str:
    """Return the verdict card. The verdict itself always comes from _verdict_text."""
    if score is None:
        return _card("info", "No result yet", "Choose a product, add a photo and click Check photo.")
    is_defect = _verdict_text(score, threshold) == "DEFECT"
    top = max(2.0 * threshold, 1.05 * score, 1e-9)
    bar = (
        '<div style="position:relative;height:8px;border-radius:4px;background:rgba(255,255,255,.3);margin-top:12px">'
        f'<div style="width:{100.0 * score / top:.1f}%;height:8px;border-radius:4px;background:#fff"></div>'
        f'<div style="position:absolute;top:-4px;left:{100.0 * threshold / top:.1f}%;width:3px;height:16px;background:#0f172a"></div></div>'
    )
    note = f"Score {score:.3f}, limit {threshold:.3f} (dark line)"
    if learned is not None and abs(threshold - learned) > 1e-6:
        note += f". You moved the limit from {learned:.3f}"
    if elapsed:
        note += f". Checked in {elapsed}"
    bar += f'<div style="font-size:13px;margin-top:6px;color:#fff">{html.escape(note)}</div>'
    if is_defect:
        return _card("defect", "\u2715 DEFECT", "Looks different from the good photos. Check the red and yellow areas.", bar)
    return _card("ok", "\u2713 OK", "Looks like the good photos.", bar)


def check_photo_ui(category: str, image_input, threshold: float):
    """Run run_inference and turn its output into the visible result."""
    if not category:
        return None, _card("info", "No product yet", "Teach the app one in the Add a product tab."), None, None
    if image_input is None:
        return None, _card("info", "No photo yet", "Add a photo first, then click Check photo."), None, None
    try:
        overlay, _, _, elapsed, score, cat = run_inference(category, image_input, threshold)
    except Exception as exc:
        return None, _card("info", "Could not check this photo", str(exc)), None, None
    learned = float(_ensure_product(category)["threshold"])
    shown = overlay.resize((660, 660), Image.Resampling.BILINEAR)  # larger on screen only
    return shown, result_card(score, float(threshold), learned, elapsed), score, cat


def change_product_ui(category: str | None):
    slider, *_ = on_category_change(category)
    return slider, None, result_card(None, 0.0, None), None, None


def clear_result_ui():
    return None, result_card(None, 0.0, None), None, None


def move_limit_ui(last_score, last_category, category, threshold: float) -> str:
    if last_score is None or last_category != category:
        return result_card(None, 0.0, None)
    return result_card(float(last_score), float(threshold), float(_ensure_product(category)["threshold"]))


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
    return _card("ok", f"\u2713 {name.strip()} is ready", text), update


LAUNCH_KWARGS = {"theme": gr.themes.Default(primary_hue="blue", neutral_hue="slate")}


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

    with gr.Blocks(title="Defect Detector", analytics_enabled=False) as demo:
        gr.Markdown("# Defect Detector\nLearns what a good product looks like, then shows what is different in new photos.")

        with gr.Tabs():
            with gr.Tab("Check a photo"):
                last_score_state = gr.State(None)
                last_category_state = gr.State(None)

                with gr.Row():
                    with gr.Column():
                        category_dd = gr.Dropdown(choices=products, value=default_cat, label="Product")
                        image_in = gr.Image(type="filepath", label="Photo to check", height=330)
                        run_btn = gr.Button("Check photo", variant="primary", size="lg")

                    with gr.Column():
                        result_out = gr.HTML(result_card(None, 0.0, None), padding=False)
                        heatmap_out = gr.Image(
                            type="pil", label="Heatmap: blue is normal, red is unusual", height=330, interactive=False
                        )

                with gr.Accordion("Sensitivity (advanced)", open=False):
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

                result_parts = [heatmap_out, result_out, last_score_state, last_category_state]
                category_dd.change(
                    fn=change_product_ui, inputs=[category_dd], outputs=[threshold_slider, *result_parts]
                )
                image_in.change(fn=clear_result_ui, inputs=None, outputs=result_parts)
                run_btn.click(
                    fn=check_photo_ui, inputs=[category_dd, image_in, threshold_slider], outputs=result_parts
                )
                threshold_slider.input(
                    fn=move_limit_ui,
                    inputs=[last_score_state, last_category_state, category_dd, threshold_slider],
                    outputs=[result_out],
                )

            with gr.Tab("Add a product"):
                with gr.Row():
                    with gr.Column(scale=3):
                        new_name = gr.Textbox(
                            label="1. Product name",
                            placeholder="my_part_01",
                            info="Letters, digits, - and _ only.",
                        )
                        new_photos = gr.File(
                            file_count="multiple",
                            file_types=["image"],
                            label="2. Good photos (no defects)",
                            height=210,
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
                        learn_btn = gr.Button("Learn product", variant="primary", size="lg")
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
