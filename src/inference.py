"""Shared model loading, TTA, and sliding-window inference utilities."""
import os
import cv2
import numpy as np
import torch

from src.models.baseline_unet import BaselineEarlyFusionUNet
from src.models.siamese_unet import SiameseUNet

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def ensure_rgb_uint8(img: np.ndarray) -> np.ndarray:
    """Converts grayscale/RGBA images into 3-channel uint8 RGB."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    elif img.shape[2] == 4:
        img = img[:, :, :3]
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def load_model_from_checkpoint(
    checkpoint_path: str,
    device: torch.device,
    model_type: str | None = None,
    encoder_name: str | None = None,
):
    """Loads BaselineEarlyFusionUNet or SiameseUNet using checkpoint metadata or overrides."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    ckpt_cfg = ckpt.get("config", {}) if isinstance(ckpt, dict) else {}
    m_cfg = dict(ckpt_cfg.get("model", {}))

    if model_type:
        m_cfg["type"] = model_type
    if encoder_name:
        m_cfg["encoder_name"] = encoder_name

    m_cfg.setdefault("type", "baseline_early_fusion")
    m_cfg.setdefault("encoder_name", "resnet18")
    m_cfg.setdefault("in_channels", 6)
    m_cfg.setdefault("classes", 1)
    m_cfg["encoder_weights"] = None  # Never download ImageNet weights during inference

    state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    resolved_type = str(m_cfg["type"]).lower()
    is_early_fusion = "baseline" in resolved_type or "early" in resolved_type
    if is_early_fusion:
        model = BaselineEarlyFusionUNet(
            encoder_name=m_cfg["encoder_name"],
            encoder_weights=None,
            in_channels=int(m_cfg.get("in_channels", 6)),
            classes=int(m_cfg.get("classes", 1)),
        )
    else:
        if "fuse_input_rgb" in m_cfg:
            fuse_input_rgb = bool(m_cfg["fuse_input_rgb"])
        else:
            # Legacy 6-stage Siamese checkpoints fused Stage-0 RGB, producing fusion_blocks.5.*
            fuse_input_rgb = any(k.startswith("fusion_blocks.5.") for k in state_dict.keys())
            m_cfg["fuse_input_rgb"] = fuse_input_rgb

        model = SiameseUNet(
            encoder_name=m_cfg["encoder_name"],
            encoder_weights=None,
            classes=int(m_cfg.get("classes", 1)),
            use_attention=bool(m_cfg.get("use_attention", True)),
            fuse_input_rgb=fuse_input_rgb,
        )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, m_cfg


@torch.no_grad()
def predict_batch_with_tta(
    model: torch.nn.Module,
    t1_batch: torch.Tensor,
    t2_batch: torch.Tensor,
    tta: bool = False,
) -> torch.Tensor:
    """Runs model inference returning probabilities [B, 1, H, W], optionally averaged over 4-way TTA."""
    probs = torch.sigmoid(model(t1_batch, t2_batch))
    if not tta:
        return probs

    # Horizontal flip
    p_h = torch.sigmoid(model(torch.flip(t1_batch, dims=[3]), torch.flip(t2_batch, dims=[3])))
    probs = probs + torch.flip(p_h, dims=[3])

    # Vertical flip
    p_v = torch.sigmoid(model(torch.flip(t1_batch, dims=[2]), torch.flip(t2_batch, dims=[2])))
    probs = probs + torch.flip(p_v, dims=[2])

    # 90-degree rotation
    p_r = torch.sigmoid(model(torch.rot90(t1_batch, k=1, dims=[2, 3]), torch.rot90(t2_batch, k=1, dims=[2, 3])))
    probs = probs + torch.rot90(p_r, k=3, dims=[2, 3])

    return probs / 4.0


def create_gaussian_weight(size: int = 256, sigma: float | None = None) -> np.ndarray:
    """Generates a 2D Gaussian window to blend overlapping patch borders smoothly."""
    if sigma is None:
        sigma = size / 4.0
    coords = np.arange(size) - (size - 1) / 2.0
    xx, yy = np.meshgrid(coords, coords)
    weight = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return (weight / np.max(weight)).astype(np.float32)


def _compute_steps(length: int, patch_size: int, stride: int) -> list[int]:
    steps = list(range(0, length - patch_size + 1, stride))
    last = length - patch_size
    if not steps or steps[-1] != last:
        steps.append(last)
    return steps


@torch.no_grad()
def sliding_window_inference(
    model: torch.nn.Module,
    t1_img: np.ndarray,
    t2_img: np.ndarray,
    device: torch.device,
    patch_size: int = 256,
    stride: int = 128,
    batch_size: int = 8,
    tta: bool = False,
) -> np.ndarray:
    """
    Runs batched sliding-window inference with 2D Gaussian blending and optional 4-way TTA.
    Expects RGB uint8 numpy arrays [H, W, 3] and returns float32 probabilities [H, W] in [0, 1].
    """
    model.eval()
    t1_rgb = ensure_rgb_uint8(t1_img)
    t2_rgb = ensure_rgb_uint8(t2_img)

    orig_h, orig_w = t1_rgb.shape[:2]
    if t2_rgb.shape[:2] != (orig_h, orig_w):
        t2_rgb = cv2.resize(t2_rgb, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    pad_h = max(0, patch_size - orig_h)
    pad_w = max(0, patch_size - orig_w)
    if pad_h > 0 or pad_w > 0:
        t1_rgb = cv2.copyMakeBorder(t1_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)
        t2_rgb = cv2.copyMakeBorder(t2_rgb, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT)

    h, w = t1_rgb.shape[:2]
    norm_t1 = (t1_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    norm_t2 = (t2_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD

    prob_map = np.zeros((h, w), dtype=np.float32)
    weight_map = np.zeros((h, w), dtype=np.float32)
    gaussian_kernel = create_gaussian_weight(size=patch_size)

    y_steps = _compute_steps(h, patch_size, stride)
    x_steps = _compute_steps(w, patch_size, stride)
    coords = [(y, x) for y in y_steps for x in x_steps]

    batch_size = max(1, int(batch_size))
    for start in range(0, len(coords), batch_size):
        chunk = coords[start : start + batch_size]
        p1_list = [norm_t1[y : y + patch_size, x : x + patch_size].transpose(2, 0, 1) for y, x in chunk]
        p2_list = [norm_t2[y : y + patch_size, x : x + patch_size].transpose(2, 0, 1) for y, x in chunk]

        t1_tensor = torch.from_numpy(np.stack(p1_list)).float().to(device)
        t2_tensor = torch.from_numpy(np.stack(p2_list)).float().to(device)

        batch_probs = predict_batch_with_tta(model, t1_tensor, t2_tensor, tta=tta)
        batch_probs_np = batch_probs.squeeze(1).cpu().numpy()

        for (y, x), probs in zip(chunk, batch_probs_np):
            prob_map[y : y + patch_size, x : x + patch_size] += probs * gaussian_kernel
            weight_map[y : y + patch_size, x : x + patch_size] += gaussian_kernel

    weight_map[weight_map == 0] = 1.0
    seamless_probs = prob_map / weight_map
    return seamless_probs[:orig_h, :orig_w]
