"""Visual and statistical verification of DualAugmentationDataset transforms.

Verifies:
1. Geometrical transformations (Flips, Rotations, Scale Crop) are 100% synchronized between T1, T2, and Mask.
2. Domain-shift & Radiometric transformations (Sync color, ColorJitter, Blur, Compression, Shadow, Shift) are applied accurately.
3. Prints dataset health stats (positive patch ratio, changed pixel ratio) and saves visual proof.
"""
import argparse
import os
import random
import sys
import cv2
import matplotlib.pyplot as plt
import numpy as np

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.datasets import DualAugmentationDataset, get_transforms
from src.utils import load_config


def compute_dataset_health(dataset: DualAugmentationDataset):
    """Computes positive patch count and changed pixel ratio over unique source files."""
    n_files = len(dataset.filenames)
    pos_files = 0
    changed_px = 0
    total_px = 0

    for idx, fname in enumerate(dataset.filenames):
        img_a = cv2.imread(os.path.join(dataset.a_dir, fname), cv2.IMREAD_COLOR)
        if img_a is None:
            continue
        mask = dataset._read_mask(fname, img_a.shape[:2])
        chg = int(np.sum(mask > 0))
        if chg > 0:
            pos_files += 1
        changed_px += chg
        total_px += mask.size

    pos_ratio = (pos_files / n_files * 100.0) if n_files > 0 else 0.0
    px_ratio = (changed_px / total_px * 100.0) if total_px > 0 else 0.0
    return {
        "unique_images": n_files,
        "dataset_len": len(dataset),
        "positive_images": pos_files,
        "positive_image_ratio": pos_ratio,
        "changed_pixel_ratio": px_ratio,
    }


def verify_dataset(
    config_path="configs/config.yaml",
    data_dir=None,
    split="train",
    num_samples=5,
    online_crop=False,
    save_path="visualizations/augmentation_verification.png",
):
    cfg = load_config(config_path) if os.path.exists(config_path) else {}
    data_cfg = cfg.get("data", {})
    aug_cfg = cfg.get("augmentation", {})

    resolved_data_dir = data_dir or data_cfg.get("processed_dir", "data/processed")
    patch_size = int(data_cfg.get("patch_size", 256))
    crops_per_image = int(data_cfg.get("crops_per_image", 8))
    change_crop_prob = float(data_cfg.get("change_crop_prob", 0.65))
    binary_threshold = int(data_cfg.get("binary_threshold", 128)) - 1

    print("=" * 65)
    print("Verifying Dual Augmentation Pipeline & Dataset Health")
    print(f"Data Dir:    {resolved_data_dir}/{split}")
    print(f"Online Crop: {online_crop} | Patch Size: {patch_size}")
    print(f"Samples:     {num_samples}")
    print("=" * 65)

    transforms = get_transforms(split=split, aug_cfg=aug_cfg, patch_size=patch_size)
    dataset = DualAugmentationDataset(
        root_dir=resolved_data_dir,
        split=split,
        transforms=transforms,
        return_raw=True,
        online_crop=online_crop,
        patch_size=patch_size,
        crops_per_image=crops_per_image,
        change_crop_prob=change_crop_prob,
        binary_threshold=binary_threshold,
    )

    if len(dataset) == 0:
        print(f"[Error] Dataset is empty at {resolved_data_dir}/{split}!")
        return False

    health = compute_dataset_health(dataset)
    print(
        f"[Health] Unique images: {health['unique_images']} | Virtual len: {health['dataset_len']}\n"
        f"[Health] Positive images: {health['positive_images']}/{health['unique_images']} "
        f"({health['positive_image_ratio']:.1f}%)\n"
        f"[Health] Changed pixel ratio: {health['changed_pixel_ratio']:.2f}%"
    )

    indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
    fig, axes = plt.subplots(len(indices), 4, figsize=(16, 4 * len(indices)))
    if len(indices) == 1:
        axes = np.expand_dims(axes, 0)

    col_titles = [
        "T1 (Augmented Input 1)",
        "T2 (Augmented Input 2)",
        "Ground Truth Mask",
        "T2 + Change Overlay",
    ]

    for row_idx, data_idx in enumerate(indices):
        item = dataset[data_idx]
        t1 = item["raw_t1"]
        t2 = item["raw_t2"]
        mask = item["raw_mask"]

        overlay = t2.copy()
        change_idx = mask > 0
        overlay[change_idx] = [255, 30, 30]
        blended = cv2.addWeighted(t2, 0.6, overlay, 0.4, 0)

        axes[row_idx, 0].imshow(t1)
        axes[row_idx, 0].axis("off")
        if row_idx == 0:
            axes[row_idx, 0].set_title(col_titles[0], fontsize=13, weight="bold")

        axes[row_idx, 1].imshow(t2)
        axes[row_idx, 1].axis("off")
        if row_idx == 0:
            axes[row_idx, 1].set_title(col_titles[1], fontsize=13, weight="bold")

        axes[row_idx, 2].imshow(mask, cmap="gray", vmin=0, vmax=1)
        axes[row_idx, 2].axis("off")
        if row_idx == 0:
            axes[row_idx, 2].set_title(col_titles[2], fontsize=13, weight="bold")

        axes[row_idx, 3].imshow(blended)
        axes[row_idx, 3].axis("off")
        if row_idx == 0:
            axes[row_idx, 3].set_title(col_titles[3], fontsize=13, weight="bold")

        axes[row_idx, 0].text(
            -0.1,
            0.5,
            f"Sample #{row_idx + 1}\n{item['filename']}",
            transform=axes[row_idx, 0].transAxes,
            va="center",
            ha="right",
            fontsize=10,
            weight="semibold",
        )

    plt.suptitle("Dual-Target Domain-Shift & Geometric Augmentation Verification", fontsize=16, weight="bold", y=1.01)
    plt.tight_layout()

    save_dir = os.path.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    print(f"\n[Success] Verification image successfully saved to:\n  -> {save_path}")
    plt.close(fig)
    return True


def main():
    parser = argparse.ArgumentParser(description="Verify dataset health and dual augmentations.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config YAML")
    parser.add_argument("--data_dir", type=str, default=None, help="Override dataset root directory")
    parser.add_argument("--split", type=str, default="train", help="Split to verify (train/val/test)")
    parser.add_argument("--num_samples", type=int, default=5, help="Number of samples to plot")
    parser.add_argument("--online_crop", action="store_true", help="Enable online random crop preview")
    parser.add_argument("--save_path", type=str, default="visualizations/augmentation_verification.png")
    args = parser.parse_args()

    verify_dataset(
        config_path=args.config,
        data_dir=args.data_dir,
        split=args.split,
        num_samples=args.num_samples,
        online_crop=args.online_crop,
        save_path=args.save_path,
    )


if __name__ == "__main__":
    main()
