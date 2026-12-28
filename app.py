"""Local Gradio demo for PatchCore MVTec AD defect detection."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import numpy as np
from PIL import Image

from defect.data import MVTecDataset, Sample
from defect.patchcore import PatchCoreExtractor, compute_heatmap, score_image

CATEGORIES = ("bottle", "carpet", "transistor")
DATA_ROOT = Path("data/mvtec")
PATCHCORE_OUT_ROOT = Path("outputs/patchcore")
PATCHCORE_RES_ROOT = Path("results/patchcore")


def _load_category_assets(category: str) -> dict[str, object]:
    if category not in CATEGORIES:
        raise ValueError(f"Unsupported category: {category}")

    res_path = PATCHCORE_RES_ROOT / f"{category}.json"
    if not res_path.is_file():
        raise FileNotFoundError(f"Missing PatchCore results JSON: {res_path}")
    with res_path.open("r", encoding="utf-8") as f:
        res_data = json.load(f)
    threshold = float(res_data["deployable_threshold"]["threshold"])

    bank_path = PATCHCORE_OUT_ROOT / category / "memory_bank.pt"
    if not bank_path.is_file():
        raise FileNotFoundError(f"Missing PatchCore memory bank: {bank_path}")

    heatmaps_path = PATCHCORE_OUT_ROOT / category / "heatmaps.npy"
    if not heatmaps_path.is_file():
        raise FileNotFoundError(f"Missing PatchCore heatmaps: {heatmaps_path}")
    heatmaps = np.load(heatmaps_path)
    vmin = float(heatmaps.min())
    vmax = float(heatmaps.max())

    import torch

    memory_bank = torch.load(bank_path, map_location="cpu", weights_only=True)
    return {
        "threshold": threshold,
        "memory_bank": memory_bank,
        "vmin": vmin,
        "vmax": vmax,
    }


def _build_examples(assets: dict[str, dict[str, object]]) -> list[list[object]]:
    examples: list[list[object]] = []
    for category in CATEGORIES:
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


def _preprocess_image(image_input: str | Path | Image.Image):
    if isinstance(image_input, Image.Image):
        rgb = image_input.convert("RGB")
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            rgb.save(tmp_path)
            ds = MVTecDataset([Sample(path=tmp_path, label=0, defect_type="upload", mask_path=None)])
            return ds[0]["image"]
        finally:
            tmp_path.unlink(missing_ok=True)

    img_path = Path(image_input)
    ds = MVTecDataset([Sample(path=img_path, label=0, defect_type="upload", mask_path=None)])
    return ds[0]["image"]


def _verdict_text(score: float, threshold: float) -> str:
    return "DEFECT" if score > threshold else "OK"


_EXTRACTOR: PatchCoreExtractor | None = None
_ASSETS: dict[str, dict[str, object]] | None = None


def _ensure_loaded() -> tuple[PatchCoreExtractor, dict[str, dict[str, object]]]:
    global _EXTRACTOR, _ASSETS
    if _ASSETS is None:
        _ASSETS = {cat: _load_category_assets(cat) for cat in CATEGORIES}
    if _EXTRACTOR is None:
        _EXTRACTOR = PatchCoreExtractor(pretrained=True).to("cpu")
        _EXTRACTOR.eval()
    return _EXTRACTOR, _ASSETS


def run_inference(
    category: str,
    image_input: str | Path | Image.Image | None,
    threshold: float,
):
    if image_input is None:
        return None, "", "Please upload an image or select an example.", "", None, None

    extractor, assets = _ensure_loaded()
    cat_assets = assets[category]

    image_tensor = _preprocess_image(image_input)
    t0 = time.perf_counter()
    heatmap = compute_heatmap(extractor, cat_assets["memory_bank"], image_tensor, sigma=4.0)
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


def on_category_change(category: str):
    _, assets = _ensure_loaded()
    thresh = float(assets[category]["threshold"])
    slider_max = max(thresh * 3.0, float(assets[category]["vmax"]))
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


def build_demo() -> gr.Blocks:
    _, assets = _ensure_loaded()
    default_cat = CATEGORIES[0]
    default_thresh = float(assets[default_cat]["threshold"])
    default_max = max(default_thresh * 3.0, float(assets[default_cat]["vmax"]))
    examples = _build_examples(assets)

    with gr.Blocks(title="PatchCore Defect Detector", analytics_enabled=False) as demo:
        gr.Markdown("# PatchCore Defect Detector (MVTec AD)")
        gr.Markdown(
            "**Note:** This demo works only for images similar to the selected MVTec category "
            "(`bottle`, `carpet`, `transistor`). Moving the threshold slider updates only the live verdict "
            "and does not change the reported evaluation results."
        )

        last_score_state = gr.State(None)
        last_category_state = gr.State(None)

        with gr.Row():
            with gr.Column():
                category_dd = gr.Dropdown(
                    choices=list(CATEGORIES),
                    value=default_cat,
                    label="Category",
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
                heatmap_out = gr.Image(type="pil", label="Heatmap Overlay (fixed scale per category)")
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

    return demo


if __name__ == "__main__":
    demo_app = build_demo()
    demo_app.launch(server_name="127.0.0.1", share=False)
