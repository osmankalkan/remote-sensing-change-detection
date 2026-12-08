"""Standalone evaluation CLI for Remote Sensing Change Detection."""
import argparse
import json
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.datasets import DualAugmentationDataset, get_transforms
from src.inference import load_model_from_checkpoint, predict_batch_with_tta
from src.metrics import ChangeDetectionMetrics, ThresholdSweeper
from src.utils import get_device, load_config


def _build_error_map(t2_rgb: np.ndarray, gt_mask: np.ndarray, pred_mask: np.ndarray) -> np.ndarray:
    """Builds a TP (Green) / FP (Red) / FN (Blue) overlay on top of T2."""
    gt = gt_mask > 0
    pred = pred_mask > 0
    tp = pred & gt
    fp = pred & (~gt)
    fn = (~pred) & gt

    overlay = t2_rgb.copy()
    overlay[tp] = [0, 220, 80]
    overlay[fp] = [255, 45, 45]
    overlay[fn] = [50, 140, 255]
    return cv2.addWeighted(t2_rgb, 0.45, overlay, 0.55, 0)


def _save_error_analysis_plot(samples: list[dict], threshold: float, save_path: str):
    if not samples:
        return
    nrows = len(samples)
    fig, axes = plt.subplots(nrows, 5, figsize=(20, 4 * nrows))
    if nrows == 1:
        axes = np.expand_dims(axes, 0)

    titles = [
        "T1 (Pre-event)",
        "T2 (Post-event)",
        "Ground Truth",
        f"Prediction (thr={threshold:.2f})",
        "Error Map (TP=G, FP=R, FN=B)",
    ]

    for row_idx, item in enumerate(samples):
        pred_bin = (item["probs"] >= threshold).astype(np.uint8)
        err_map = _build_error_map(item["t2"], item["gt"], pred_bin)

        axes[row_idx, 0].imshow(item["t1"])
        axes[row_idx, 1].imshow(item["t2"])
        axes[row_idx, 2].imshow(item["gt"], cmap="gray", vmin=0, vmax=1)
        axes[row_idx, 3].imshow(pred_bin, cmap="magma", vmin=0, vmax=1)
        axes[row_idx, 4].imshow(err_map)

        for col_idx in range(5):
            axes[row_idx, col_idx].axis("off")
            if row_idx == 0:
                axes[row_idx, col_idx].set_title(titles[col_idx], fontsize=12, weight="bold")

        axes[row_idx, 0].text(
            -0.06,
            0.5,
            item["filename"],
            transform=axes[row_idx, 0].transAxes,
            va="center",
            ha="right",
            fontsize=9,
            weight="bold",
        )

    plt.suptitle("Evaluation & Error Analysis", fontsize=15, weight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def evaluate(args):
    cfg = load_config(args.config) if os.path.exists(args.config) else {}
    data_cfg = cfg.get("data", {})
    data_dir = args.data_dir or data_cfg.get("processed_dir", "data/processed")
    patch_size = int(data_cfg.get("patch_size", 256))
    binary_threshold = int(data_cfg.get("binary_threshold", 128)) - 1

    device = get_device(args.device)
    model, m_cfg = load_model_from_checkpoint(
        checkpoint_path=args.checkpoint,
        device=device,
        model_type=args.model_type,
        encoder_name=args.encoder_name,
    )
    print(f"[Eval] Model: {m_cfg['type']} ({m_cfg['encoder_name']}) | Split: {args.split} | TTA: {args.tta}")

    dataset = DualAugmentationDataset(
        root_dir=data_dir,
        split=args.split,
        transforms=get_transforms("val", patch_size=patch_size),
        return_raw=True,
        online_crop=False,
        patch_size=patch_size,
        binary_threshold=binary_threshold,
    )
    if len(dataset) == 0:
        raise RuntimeError(f"Evaluation split is empty: {os.path.join(data_dir, args.split)}")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    metrics = ChangeDetectionMetrics(threshold=args.threshold)
    sweeper = ThresholdSweeper()

    vis_pos = []
    vis_neg = []

    for batch in loader:
        t1 = batch["t1"].to(device, non_blocking=True)
        t2 = batch["t2"].to(device, non_blocking=True)
        targets = batch["mask"].to(device, non_blocking=True)

        probs = predict_batch_with_tta(model, t1, t2, tta=args.tta)
        metrics.update(probs, targets, from_logits=False)
        sweeper.update(probs, targets, from_logits=False)

        if args.num_vis > 0 and (len(vis_pos) < args.num_vis):
            probs_np = probs.squeeze(1).cpu().numpy()
            for i in range(probs_np.shape[0]):
                gt_np = batch["raw_mask"][i].numpy() if isinstance(batch["raw_mask"], torch.Tensor) else batch["raw_mask"][i]
                t1_np = batch["raw_t1"][i].numpy() if isinstance(batch["raw_t1"], torch.Tensor) else batch["raw_t1"][i]
                t2_np = batch["raw_t2"][i].numpy() if isinstance(batch["raw_t2"], torch.Tensor) else batch["raw_t2"][i]
                entry = {
                    "t1": t1_np,
                    "t2": t2_np,
                    "gt": gt_np,
                    "probs": probs_np[i],
                    "filename": batch["filename"][i],
                }
                if gt_np.any():
                    if len(vis_pos) < args.num_vis:
                        vis_pos.append(entry)
                elif len(vis_neg) < args.num_vis:
                    vis_neg.append(entry)

    scores = metrics.compute()
    sweep_res = sweeper.compute(optimize_for="iou")

    os.makedirs(args.save_dir, exist_ok=True)
    results = {
        "default_threshold": args.threshold,
        "metrics": scores,
        "threshold_sweep": sweep_res,
        "metadata": {
            "checkpoint": args.checkpoint,
            "split": args.split,
            "data_dir": data_dir,
            "tta": args.tta,
            "num_samples": len(dataset),
            "model_config": m_cfg,
        },
    }

    metrics_path = os.path.join(args.save_dir, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    vis_samples = (vis_pos + vis_neg)[: args.num_vis]
    vis_path = os.path.join(args.save_dir, "error_analysis.png")
    if vis_samples:
        _save_error_analysis_plot(vis_samples, threshold=args.threshold, save_path=vis_path)

    print(
        f"\n[Results @ thr={args.threshold:.2f}] "
        f"IoU: {scores['iou']:.4f} | F1: {scores['f1']:.4f} | "
        f"Precision: {scores['precision']:.4f} | Recall: {scores['recall']:.4f} | OA: {scores['oa']:.4f}"
    )
    print(
        f"[Threshold Sweep] Best IoU: {sweep_res['best_iou']:.4f} @ thr={sweep_res['best_iou_threshold']:.2f} | "
        f"Best F1: {sweep_res['best_f1']:.4f} @ thr={sweep_res['best_f1_threshold']:.2f}"
    )
    print(f"[Saved] {metrics_path}")
    if vis_samples:
        print(f"[Saved] {vis_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained Change Detection model.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pth)")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML")
    parser.add_argument("--data_dir", type=str, default=None, help="Override dataset root directory")
    parser.add_argument("--split", type=str, default="test", help="Dataset split to evaluate")
    parser.add_argument("--batch_size", type=int, default=16, help="Evaluation batch size")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader worker count")
    parser.add_argument("--threshold", type=float, default=0.5, help="Primary decision threshold")
    parser.add_argument("--tta", action="store_true", help="Enable 4-way Test-Time Augmentation")
    parser.add_argument("--save_dir", type=str, default="outputs/eval", help="Output directory for metrics & plots")
    parser.add_argument("--num_vis", type=int, default=6, help="Number of samples in error_analysis.png")
    parser.add_argument("--model_type", type=str, default=None, help="Override model type if checkpoint lacks config")
    parser.add_argument("--encoder_name", type=str, default=None, help="Override encoder name if checkpoint lacks config")
    parser.add_argument("--device", type=str, default="auto", help="Compute device (auto, cuda, mps, cpu)")
    args = parser.parse_args()
    evaluate(args)


if __name__ == "__main__":
    main()
