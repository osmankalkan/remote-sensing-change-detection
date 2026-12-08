"""Interactive Web Application for Remote Sensing Change Detection using Gradio."""
import os
import cv2
import matplotlib
import numpy as np
import gradio as gr

from src.inference import ensure_rgb_uint8, load_model_from_checkpoint, sliding_window_inference
from src.models.baseline_unet import BaselineEarlyFusionUNet
from src.utils import get_device

DEVICE = get_device("auto")
DEFAULT_CKPT = os.environ.get("CHECKPOINT_PATH", "checkpoints/best_model.pth")
MODEL = None
MODEL_META = {"type": "unloaded", "encoder_name": "none", "loaded": False}


def load_model(weights_path: str = DEFAULT_CKPT):
    global MODEL, MODEL_META
    if MODEL is None:
        if os.path.exists(weights_path):
            model, m_cfg = load_model_from_checkpoint(weights_path, device=DEVICE)
            MODEL = model
            MODEL_META = {
                "type": m_cfg.get("type", "unknown"),
                "encoder_name": m_cfg.get("encoder_name", "unknown"),
                "loaded": True,
                "path": weights_path,
            }
            print(f"[App] Loaded {MODEL_META['type']} ({MODEL_META['encoder_name']}) from {weights_path}")
        else:
            print(f"[App Warning] No checkpoint found at {weights_path}. Using untrained fallback model.")
            model = BaselineEarlyFusionUNet(
                encoder_name="resnet18",
                encoder_weights=None,
                in_channels=6,
                classes=1,
            ).to(DEVICE)
            model.eval()
            MODEL = model
            MODEL_META = {
                "type": "baseline_early_fusion (untrained)",
                "encoder_name": "resnet18",
                "loaded": False,
                "path": weights_path,
            }
    return MODEL


def _probs_to_heatmap_rgb(probs: np.ndarray) -> np.ndarray:
    """Converts [H, W] probabilities in [0, 1] to an inferno uint8 RGB heatmap."""
    cmap = matplotlib.colormaps["inferno"] if hasattr(matplotlib, "colormaps") else matplotlib.cm.get_cmap("inferno")
    rgba = cmap(np.clip(probs, 0.0, 1.0))
    return (rgba[:, :, :3] * 255.0).astype(np.uint8)


def predict_change(t1_img, t2_img, threshold=0.5, use_tta=True):
    """Runs native-resolution sliding-window inference for the Gradio UI."""
    if t1_img is None or t2_img is None:
        return None, None, None, "Please upload both T1 and T2 images."

    model = load_model()
    t1_rgb = ensure_rgb_uint8(t1_img)
    t2_rgb = ensure_rgb_uint8(t2_img)
    h, w = t1_rgb.shape[:2]
    if t2_rgb.shape[:2] != (h, w):
        t2_rgb = cv2.resize(t2_rgb, (w, h), interpolation=cv2.INTER_LINEAR)

    probs = sliding_window_inference(
        model=model,
        t1_img=t1_rgb,
        t2_img=t2_rgb,
        device=DEVICE,
        patch_size=256,
        stride=128,
        batch_size=8,
        tta=bool(use_tta),
    )

    heatmap_rgb = _probs_to_heatmap_rgb(probs)
    binary_mask = (probs >= float(threshold)).astype(np.uint8) * 255

    overlay = t2_rgb.copy()
    overlay[binary_mask > 0] = [255, 30, 30]
    blended = cv2.addWeighted(t2_rgb, 0.65, overlay, 0.35, 0)

    change_pixels = int(np.sum(binary_mask > 0))
    total_pixels = h * w
    ratio = (change_pixels / total_pixels) * 100.0 if total_pixels > 0 else 0.0
    max_conf = float(probs.max()) * 100.0

    warn = "" if MODEL_META["loaded"] else "\n> **Warning:** No trained checkpoint found; predictions come from an initialized model.\n"
    stats = (
        f"### Change Detection Summary\n"
        f"{warn}"
        f"- **Model:** `{MODEL_META['type']}` (`{MODEL_META['encoder_name']}`)\n"
        f"- **Resolution:** {w} x {h} (Sliding Window 256x256, stride 128)\n"
        f"- **4-Way TTA:** {'ON' if use_tta else 'OFF'}\n"
        f"- **Max Confidence:** {max_conf:.1f}%\n"
        f"- **Changed Area Ratio:** {ratio:.2f}%\n"
        f"- **Changed Pixels:** {change_pixels:,} / {total_pixels:,}\n"
        f"- **Threshold:** {threshold}\n"
        f"- **Device:** `{DEVICE}`\n"
    )

    return heatmap_rgb, binary_mask, blended, stats


def build_app():
    with gr.Blocks(title="Remote Sensing Change Detection") as demo:
        gr.Markdown(
            "# Remote Sensing Building Change Detection\n"
            "Compare bitemporal satellite imagery (T1 vs. T2) using native-resolution sliding-window inference."
        )

        with gr.Row():
            with gr.Column():
                input_t1 = gr.Image(label="T1 (Pre-event Satellite Image)", type="numpy")
                input_t2 = gr.Image(label="T2 (Post-event Satellite Image)", type="numpy")
                threshold_slider = gr.Slider(0.05, 0.95, value=0.5, step=0.05, label="Decision Threshold")
                tta_checkbox = gr.Checkbox(value=True, label="Use 4-Way Test-Time Augmentation (TTA)")
                btn_run = gr.Button("Detect Changes", variant="primary")
            with gr.Column():
                output_heatmap = gr.Image(label="Change Probability Heatmap", type="numpy")
                output_mask = gr.Image(label="Binary Change Mask", type="numpy")
                output_overlay = gr.Image(label="Change Overlay on T2", type="numpy")
                output_stats = gr.Markdown()

        btn_run.click(
            fn=predict_change,
            inputs=[input_t1, input_t2, threshold_slider, tta_checkbox],
            outputs=[output_heatmap, output_mask, output_overlay, output_stats],
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)
