"""Seamless sliding-window inference CLI for large bitemporal satellite images."""
import argparse
import os
import sys
import time

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
import numpy as np

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.inference import (
    create_gaussian_weight,
    load_model_from_checkpoint,
    sliding_window_inference,
)
from src.utils import get_device

__all__ = ["create_gaussian_weight", "sliding_window_inference", "main"]


def _save_heatmap_figure(t1_rgb, t2_rgb, probs, overlay_rgb, threshold, save_path):
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow(t1_rgb)
    axes[0].set_title("T1 (Pre-event)")
    axes[0].axis("off")

    axes[1].imshow(t2_rgb)
    axes[1].set_title("T2 (Post-event)")
    axes[1].axis("off")

    im = axes[2].imshow(probs, cmap="inferno", vmin=0.0, vmax=1.0)
    axes[2].set_title(f"Probability Heatmap (max={probs.max():.2f})")
    axes[2].axis("off")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    axes[3].imshow(overlay_rgb)
    axes[3].set_title(f"Overlay (thr={threshold:.2f})")
    axes[3].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Seamless inference on full-sized satellite images.")
    parser.add_argument("--t1", type=str, required=True, help="Path to T1 (pre-event) image")
    parser.add_argument("--t2", type=str, required=True, help="Path to T2 (post-event) image")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth", help="Model checkpoint path")
    parser.add_argument("--output", type=str, default="outputs/large_prediction.png", help="Output binary mask path")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold in [0, 1]")
    parser.add_argument("--patch_size", type=int, default=256, help="Sliding window patch size")
    parser.add_argument("--stride", type=int, default=128, help="Sliding window stride")
    parser.add_argument("--batch_size", type=int, default=8, help="Patch inference batch size")
    parser.add_argument("--tta", action="store_true", help="Enable 4-way Test-Time Augmentation")
    parser.add_argument("--save_heatmap", action="store_true", help="Save 4-panel probability heatmap figure")
    parser.add_argument("--model_type", type=str, default=None, help="Override model type if checkpoint lacks config")
    parser.add_argument("--encoder_name", type=str, default=None, help="Override encoder name if checkpoint lacks config")
    parser.add_argument("--device", type=str, default="auto", help="Compute device (auto, cuda, mps, cpu)")
    args = parser.parse_args()

    t1_bgr = cv2.imread(args.t1, cv2.IMREAD_COLOR)
    if t1_bgr is None:
        raise FileNotFoundError(f"Could not read T1 image: {args.t1}")
    t2_bgr = cv2.imread(args.t2, cv2.IMREAD_COLOR)
    if t2_bgr is None:
        raise FileNotFoundError(f"Could not read T2 image: {args.t2}")

    t1_rgb = cv2.cvtColor(t1_bgr, cv2.COLOR_BGR2RGB)
    t2_rgb = cv2.cvtColor(t2_bgr, cv2.COLOR_BGR2RGB)

    device = get_device(args.device)
    model, m_cfg = load_model_from_checkpoint(
        checkpoint_path=args.checkpoint,
        device=device,
        model_type=args.model_type,
        encoder_name=args.encoder_name,
    )
    print(f"[Model] Loaded {m_cfg['type']} ({m_cfg['encoder_name']}) from {args.checkpoint}")

    t0 = time.time()
    probs = sliding_window_inference(
        model=model,
        t1_img=t1_rgb,
        t2_img=t2_rgb,
        device=device,
        patch_size=args.patch_size,
        stride=args.stride,
        batch_size=args.batch_size,
        tta=args.tta,
    )
    elapsed = time.time() - t0

    binary_mask = (probs >= args.threshold).astype(np.uint8) * 255
    if t2_rgb.shape[:2] != t1_rgb.shape[:2]:
        t2_vis = cv2.resize(t2_rgb, (t1_rgb.shape[1], t1_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    else:
        t2_vis = t2_rgb

    overlay = t2_vis.copy()
    overlay[binary_mask > 0] = [255, 30, 30]
    blended = cv2.addWeighted(t2_vis, 0.65, overlay, 0.35, 0)

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    stem, ext = os.path.splitext(args.output)
    ext = ext or ".png"
    overlay_path = f"{stem}_overlay{ext}"

    cv2.imwrite(args.output, binary_mask)
    cv2.imwrite(overlay_path, cv2.cvtColor(blended, cv2.COLOR_RGB2BGR))

    if args.save_heatmap:
        heatmap_path = f"{stem}_heatmap{ext}"
        _save_heatmap_figure(t1_rgb, t2_vis, probs, blended, args.threshold, heatmap_path)
        print(f"[Output] Heatmap figure saved to: {heatmap_path}")

    changed_px = int(np.sum(binary_mask > 0))
    total_px = binary_mask.size
    ratio = (changed_px / total_px) * 100.0 if total_px > 0 else 0.0
    print(
        f"[Done] Inference time: {elapsed:.2f}s | TTA: {args.tta}\n"
        f"  -> Max probability: {float(probs.max()):.4f}\n"
        f"  -> Changed area:    {ratio:.2f}% ({changed_px:,} / {total_px:,} px)\n"
        f"  -> Mask saved to:   {args.output}\n"
        f"  -> Overlay saved to:{overlay_path}"
    )


if __name__ == "__main__":
    main()
