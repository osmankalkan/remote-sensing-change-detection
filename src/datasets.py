"""Dual Augmentation Dataset and DataLoaders for Remote Sensing Change Detection."""
import os
import random
import cv2
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Prevent OpenCV from spawning its own thread pool inside every DataLoader worker
# (on 2-vCPU machines such as Google Colab this oversubscription slows training a lot).
cv2.setNumThreads(0)

IMG_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def _gauss_noise(p: float):
    """GaussNoise compatible with both Albumentations 1.x (var_limit) and >=1.4.18/2.x (std_range)."""
    try:
        return A.GaussNoise(std_range=(0.02, 0.1), p=p)
    except TypeError:
        # Legacy API: variance in absolute pixel units (std ~5-25 on a 0-255 scale)
        # pyrefly: ignore [unexpected-keyword]
        return A.GaussNoise(var_limit=(25.0, 625.0), p=p)


def _image_compression(p: float, quality_range=(55, 95)):
    """ImageCompression compatible with both Albumentations 1.x and 2.x."""
    try:
        return A.ImageCompression(quality_range=tuple(quality_range), p=p)
    except TypeError:
        # pyrefly: ignore [unexpected-keyword]
        return A.ImageCompression(
            quality_lower=quality_range[0],
            quality_upper=quality_range[1],
            p=p,
        )


def _random_resized_crop(patch_size: int, scale=(0.6, 1.0), p: float = 0.4):
    """RandomResizedCrop compatible with both Albumentations 1.x and 2.x."""
    scale_t = (float(scale[0]), float(scale[1]))
    try:
        return A.RandomResizedCrop(
            size=(patch_size, patch_size),
            scale=scale_t,
            ratio=(0.85, 1.15),
            p=p,
        )
    except TypeError:
        # pyrefly: ignore [unexpected-keyword]
        return A.RandomResizedCrop(
            height=patch_size,
            width=patch_size,
            scale=scale_t,
            ratio=(0.85, 1.15),
            p=p,
        )


def _random_shadow(p: float):
    """RandomShadow compatible with both Albumentations 1.x and 2.x."""
    try:
        return A.RandomShadow(
            shadow_roi=(0.0, 0.0, 1.0, 1.0),
            num_shadows_limit=(1, 2),
            shadow_dimension=5,
            p=p,
        )
    except TypeError:
        return A.RandomShadow(shadow_roi=(0.0, 0.0, 1.0, 1.0), p=p)


def _async_shift(max_px: int, p: float):
    """Small translation jitter on T2 to simulate satellite co-registration/parallax offsets."""
    if max_px <= 0 or p <= 0.0:
        return None
    tx = (-int(max_px), int(max_px))
    try:
        return A.Affine(
            translate_px={"x": tx, "y": tx},
            border_mode=cv2.BORDER_REFLECT_101,
            p=p,
        )
    except TypeError:
        # pyrefly: ignore [unexpected-keyword]
        return A.Affine(
            translate_px={"x": tx, "y": tx},
            mode=cv2.BORDER_REFLECT_101,
            p=p,
        )


def _worker_init_fn(worker_id: int):
    """Seed Python and NumPy RNGs deterministically per DataLoader worker."""
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def get_transforms(split: str = "train", aug_cfg: dict | None = None, patch_size: int = 256):
    """
    Constructs the Albumentations transformation pipelines:
    1. Synchronous Geometric Transforms: Applied simultaneously to T1, T2, and Mask.
    2. Synchronous Domain-Shift Color Transforms: Applied identically to T1 and T2.
    3. Asynchronous Radiometric & Alignment Transforms: Applied independently to T1/T2.
    4. Normalization: ImageNet standard mean & std.
    """
    cfg = aug_cfg or {}

    if split == "train":
        hflip_p = float(cfg.get("horizontal_flip_prob", 0.5))
        vflip_p = float(cfg.get("vertical_flip_prob", 0.5))
        rot90_p = float(cfg.get("random_rotate90_prob", 0.5))
        scale_crop_p = float(cfg.get("scale_crop_prob", 0.4))
        scale_range = cfg.get("scale_range", (0.6, 1.0))

        temporal_swap_prob = float(cfg.get("temporal_swap_prob", 0.5))
        sync_hsv_p = float(cfg.get("sync_hsv_prob", 0.4))
        sync_rgb_p = float(cfg.get("sync_rgb_shift_prob", 0.25))

        jitter_p = float(cfg.get("color_jitter_prob", 0.4))
        bc_p = float(cfg.get("brightness_contrast_prob", 0.4))
        noise_p = float(cfg.get("gaussian_noise_prob", 0.25))
        blur_p = float(cfg.get("gaussian_blur_prob", 0.2))
        jpeg_p = float(cfg.get("jpeg_compression_prob", 0.25))
        shadow_p = float(cfg.get("random_shadow_prob", 0.2))

        async_shift_p = float(cfg.get("async_shift_prob", 0.3))
        async_shift_px = int(cfg.get("async_shift_px", 4))

        geo_ops = [
            A.HorizontalFlip(p=hflip_p),
            A.VerticalFlip(p=vflip_p),
            A.RandomRotate90(p=rot90_p),
        ]
        if scale_crop_p > 0.0:
            geo_ops.append(_random_resized_crop(patch_size=patch_size, scale=scale_range, p=scale_crop_p))

        geometric_transform = A.Compose(
            geo_ops,
            additional_targets={"image2": "image"},
        )

        sync_color_ops = []
        if sync_hsv_p > 0.0:
            sync_color_ops.append(
                A.HueSaturationValue(
                    hue_shift_limit=20,
                    sat_shift_limit=30,
                    val_shift_limit=20,
                    p=sync_hsv_p,
                )
            )
        if sync_rgb_p > 0.0:
            sync_color_ops.append(
                A.RGBShift(
                    r_shift_limit=20,
                    g_shift_limit=20,
                    b_shift_limit=20,
                    p=sync_rgb_p,
                )
            )
        sync_color_transform = (
            A.Compose(sync_color_ops, additional_targets={"image2": "image"})
            if sync_color_ops
            else None
        )

        def _make_radiometric():
            ops = [
                A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=jitter_p),
                A.RandomBrightnessContrast(p=bc_p),
                _gauss_noise(p=noise_p),
                A.GaussianBlur(blur_limit=(3, 5), p=blur_p),
                _image_compression(p=jpeg_p, quality_range=(55, 95)),
                _random_shadow(p=shadow_p),
            ]
            return A.Compose(ops)

        radiometric_t1 = _make_radiometric()
        radiometric_t2 = _make_radiometric()
        async_shift_op = _async_shift(max_px=async_shift_px, p=async_shift_p)
        async_shift_t2 = A.Compose([async_shift_op]) if async_shift_op is not None else None
    else:
        geometric_transform = None
        sync_color_transform = None
        radiometric_t1 = None
        radiometric_t2 = None
        async_shift_t2 = None
        temporal_swap_prob = 0.0

    norm_transform = A.Compose(
        [
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )

    return {
        "geometric": geometric_transform,
        "sync_color": sync_color_transform,
        "radiometric_t1": radiometric_t1,
        "radiometric_t2": radiometric_t2,
        "async_shift_t2": async_shift_t2,
        "temporal_swap_prob": temporal_swap_prob,
        "normalize": norm_transform,
    }


class DualAugmentationDataset(Dataset):
    """
    Dataset loader for bitemporal remote sensing change detection.
    Reads triplets:
      - T1 image (A)
      - T2 image (B)
      - Ground Truth mask (label or label1+label2: 0=no change, 1=change)
    """

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        transforms=None,
        return_raw: bool = False,
        online_crop: bool = False,
        patch_size: int = 256,
        crops_per_image: int = 8,
        change_crop_prob: float = 0.65,
        binary_threshold: int = 127,
        dataset_name: str = "",
    ):
        super().__init__()
        self.base_root = root_dir
        self.root_dir = os.path.join(root_dir, split)
        self.split = split
        self.patch_size = int(patch_size)
        self.transforms = transforms or get_transforms(split, patch_size=self.patch_size)
        self.return_raw = bool(return_raw)
        self.online_crop = bool(online_crop)
        self.crops_per_image = max(1, int(crops_per_image))
        self.change_crop_prob = float(change_crop_prob)
        self.binary_threshold = int(binary_threshold)
        self.dataset_name = dataset_name or os.path.basename(os.path.normpath(root_dir))

        self.a_dir = os.path.join(self.root_dir, "A")
        self.b_dir = os.path.join(self.root_dir, "B")
        self.lbl_dir = os.path.join(self.root_dir, "label")
        self.lbl1_dir = os.path.join(self.root_dir, "label1")
        self.lbl2_dir = os.path.join(self.root_dir, "label2")
        self.has_dual_labels = (
            not os.path.isdir(self.lbl_dir)
            and os.path.isdir(self.lbl1_dir)
            and os.path.isdir(self.lbl2_dir)
        )

        if not os.path.exists(self.a_dir):
            raise FileNotFoundError(f"Directory not found: {self.a_dir}")
        if not os.path.exists(self.b_dir):
            raise FileNotFoundError(f"Directory not found: {self.b_dir}")

        a_files = sorted(f for f in os.listdir(self.a_dir) if f.lower().endswith(IMG_EXTENSIONS))
        b_files = set(os.listdir(self.b_dir))
        self.filenames = [f for f in a_files if f in b_files]

        missing_b = len(a_files) - len(self.filenames)
        if missing_b > 0:
            print(f"[Dataset Warning] {missing_b} files in {self.a_dir} have no counterpart in B and were skipped.")

        if os.path.isdir(self.lbl_dir):
            lbl_files = set(os.listdir(self.lbl_dir))
            missing_lbl = sum(1 for f in self.filenames if f not in lbl_files)
            if missing_lbl > 0:
                print(f"[Dataset Warning] {missing_lbl} samples in '{split}' have no label (treated as no-change).")
        elif self.has_dual_labels:
            lbl1_files = set(os.listdir(self.lbl1_dir))
            missing_lbl = sum(1 for f in self.filenames if f not in lbl1_files)
            if missing_lbl > 0:
                print(f"[Dataset Warning] {missing_lbl} samples in '{split}' have no label1 (treated as no-change).")

        if len(self.filenames) == 0:
            print(f"[Dataset Warning] No images found in {self.a_dir}")

        # Only multiply virtual length when training with online_crop on full-resolution (> patch_size) images.
        self.effective_crops = 1
        if self.split == "train" and self.online_crop and len(self.filenames) > 0:
            probe_img = cv2.imread(os.path.join(self.a_dir, self.filenames[0]), cv2.IMREAD_COLOR)
            if probe_img is not None:
                ph, pw = probe_img.shape[:2]
                if ph > self.patch_size or pw > self.patch_size:
                    self.effective_crops = self.crops_per_image

    def __len__(self):
        return len(self.filenames) * self.effective_crops

    def _binarize_mask(self, mask: np.ndarray) -> np.ndarray:
        if mask.max() > 1:
            return (mask > self.binary_threshold).astype(np.uint8)
        return (mask > 0).astype(np.uint8)

    def _read_mask(self, filename: str, shape_hw: tuple[int, int]) -> np.ndarray:
        if self.has_dual_labels:
            p1 = os.path.join(self.lbl1_dir, filename)
            p2 = os.path.join(self.lbl2_dir, filename)
            mask = np.zeros(shape_hw, dtype=np.uint8)
            if os.path.exists(p1):
                m1 = cv2.imread(p1, cv2.IMREAD_GRAYSCALE)
                if m1 is None:
                    raise ValueError(f"Could not read label: {p1}")
                mask |= self._binarize_mask(m1)
            if os.path.exists(p2):
                m2 = cv2.imread(p2, cv2.IMREAD_GRAYSCALE)
                if m2 is None:
                    raise ValueError(f"Could not read label: {p2}")
                mask |= self._binarize_mask(m2)
            return mask

        path_lbl = os.path.join(self.lbl_dir, filename)
        if os.path.exists(path_lbl):
            mask = cv2.imread(path_lbl, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"Could not read label: {path_lbl}")
            return self._binarize_mask(mask)

        return np.zeros(shape_hw, dtype=np.uint8)

    def _sample_online_crop(self, img_a: np.ndarray, img_b: np.ndarray, mask: np.ndarray):
        h, w = img_a.shape[:2]
        if not (self.split == "train" and self.online_crop and (h > self.patch_size or w > self.patch_size)):
            return img_a, img_b, mask

        min_crop = max(64, int(self.patch_size * 0.65))
        max_crop = min(h, w, int(self.patch_size * 1.5))
        if min_crop > max_crop:
            crop_size = min(h, w)
        else:
            crop_size = random.randint(min_crop, max_crop)

        if mask.any() and random.random() < self.change_crop_prob:
            pos = np.argwhere(mask > 0)
            cy, cx = pos[random.randrange(len(pos))]
            y_min = max(0, int(cy) - crop_size + 1)
            y_max = min(h - crop_size, int(cy))
            x_min = max(0, int(cx) - crop_size + 1)
            x_max = min(w - crop_size, int(cx))
            top = random.randint(y_min, max(y_min, y_max))
            left = random.randint(x_min, max(x_min, x_max))
        else:
            top = random.randint(0, h - crop_size)
            left = random.randint(0, w - crop_size)

        crop_a = img_a[top : top + crop_size, left : left + crop_size]
        crop_b = img_b[top : top + crop_size, left : left + crop_size]
        crop_m = mask[top : top + crop_size, left : left + crop_size]

        if crop_size != self.patch_size:
            target = (self.patch_size, self.patch_size)
            crop_a = cv2.resize(crop_a, target, interpolation=cv2.INTER_LINEAR)
            crop_b = cv2.resize(crop_b, target, interpolation=cv2.INTER_LINEAR)
            crop_m = cv2.resize(crop_m, target, interpolation=cv2.INTER_NEAREST)

        return crop_a, crop_b, crop_m

    def sample_has_change(self, idx: int) -> bool:
        """Fast check whether the underlying image for sample idx contains any change pixels."""
        file_idx = idx // self.effective_crops
        filename = self.filenames[file_idx]
        if self.has_dual_labels:
            for d in (self.lbl1_dir, self.lbl2_dir):
                p = os.path.join(d, filename)
                if os.path.exists(p):
                    m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
                    if m is not None and self._binarize_mask(m).any():
                        return True
            return False
        p = os.path.join(self.lbl_dir, filename)
        if not os.path.exists(p):
            return False
        m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        return m is not None and bool(self._binarize_mask(m).any())

    def __getitem__(self, idx):
        file_idx = idx // self.effective_crops
        filename = self.filenames[file_idx]
        path_a = os.path.join(self.a_dir, filename)
        path_b = os.path.join(self.b_dir, filename)

        img_a = cv2.imread(path_a, cv2.IMREAD_COLOR)
        if img_a is None:
            raise ValueError(f"Could not read image: {path_a}")
        img_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2RGB)

        img_b = cv2.imread(path_b, cv2.IMREAD_COLOR)
        if img_b is None:
            raise ValueError(f"Could not read image: {path_b}")
        img_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2RGB)

        mask = self._read_mask(filename, img_a.shape[:2])

        # 1. Online change-aware random crop (when training directly on large images)
        img_a, img_b, mask = self._sample_online_crop(img_a, img_b, mask)

        # 2. Temporal swap (T1 <-> T2; binary change mask is symmetric)
        swap_prob = float(self.transforms.get("temporal_swap_prob", 0.0))
        if self.split == "train" and swap_prob > 0.0 and random.random() < swap_prob:
            img_a, img_b = img_b, img_a

        # 3. Synchronous geometric transformations
        if self.transforms.get("geometric") is not None:
            augmented = self.transforms["geometric"](
                image=img_a,
                image2=img_b,
                mask=mask,
            )
            img_a = augmented["image"]
            img_b = augmented["image2"]
            mask = (augmented["mask"] > 0).astype(np.uint8)

        # 4. Synchronous domain-shift color transformations (applied identically to T1 & T2)
        if self.transforms.get("sync_color") is not None:
            color_aug = self.transforms["sync_color"](image=img_a, image2=img_b)
            img_a = color_aug["image"]
            img_b = color_aug["image2"]

        # 5. Asynchronous radiometric & small alignment transformations (T1 / T2 independently)
        if self.transforms.get("radiometric_t1") is not None:
            img_a = self.transforms["radiometric_t1"](image=img_a)["image"]
        if self.transforms.get("radiometric_t2") is not None:
            img_b = self.transforms["radiometric_t2"](image=img_b)["image"]
        if self.transforms.get("async_shift_t2") is not None:
            img_b = self.transforms["async_shift_t2"](image=img_b)["image"]

        # 6. Normalize & convert to PyTorch tensors
        norm_a = self.transforms["normalize"](image=img_a)["image"]
        norm_b = self.transforms["normalize"](image=img_b)["image"]
        mask_tensor = torch.from_numpy(mask).float().unsqueeze(0)  # [1, H, W]

        sample = {
            "t1": norm_a,
            "t2": norm_b,
            "mask": mask_tensor,
            "filename": filename,
        }
        if self.return_raw:
            sample["raw_t1"] = img_a.copy()
            sample["raw_t2"] = img_b.copy()
            sample["raw_mask"] = mask.copy()

        return sample


def _parse_dataset_entries(data_cfg: dict) -> list[dict]:
    """Parses data.datasets (or falls back to data.processed_dir) into normalized specs."""
    entries = data_cfg.get("datasets") or [data_cfg["processed_dir"]]
    specs = []
    for entry in entries:
        if isinstance(entry, str):
            specs.append({
                "path": entry,
                "name": os.path.basename(os.path.normpath(entry)),
                "weight": 1.0,
            })
        elif isinstance(entry, dict):
            path = entry["path"]
            specs.append({
                "path": path,
                "name": entry.get("name") or os.path.basename(os.path.normpath(path)),
                "weight": float(entry.get("weight", 1.0)),
            })
        else:
            raise ValueError(f"Unsupported dataset config entry: {entry!r}")
    return specs


def _build_balanced_sampler(
    datasets: list[DualAugmentationDataset],
    dataset_weights: list[float],
    change_sample_ratio: float,
) -> WeightedRandomSampler:
    """Computes per-sample weights balancing positive vs empty patches across datasets."""
    all_weights = []
    ratio = min(max(float(change_sample_ratio), 0.01), 0.99)

    for ds, ds_weight in zip(datasets, dataset_weights):
        n_files = len(ds.filenames)
        file_has_change = [ds.sample_has_change(i * ds.effective_crops) for i in range(n_files)]
        n_pos = sum(file_has_change) * ds.effective_crops
        n_neg = (n_files - sum(file_has_change)) * ds.effective_crops

        if n_pos > 0 and n_neg > 0:
            pos_w = (ratio / n_pos) * ds_weight
            neg_w = ((1.0 - ratio) / n_neg) * ds_weight
        else:
            uniform_w = ds_weight / max(len(ds), 1)
            pos_w = uniform_w
            neg_w = uniform_w

        for has_chg in file_has_change:
            w = pos_w if has_chg else neg_w
            all_weights.extend([w] * ds.effective_crops)

    return WeightedRandomSampler(
        weights=torch.DoubleTensor(all_weights),
        num_samples=len(all_weights),
        replacement=True,
    )


def get_dataloaders(config: dict):
    """Factory creating train and validation DataLoaders from configuration dict."""
    data_cfg = config["data"]
    aug_cfg = config.get("augmentation", {})

    batch_size = int(config["training"]["batch_size"])
    num_workers = int(data_cfg.get("num_workers", 2))
    patch_size = int(data_cfg.get("patch_size", 256))
    online_crop = bool(data_cfg.get("online_crop", False))
    crops_per_image = int(data_cfg.get("crops_per_image", 8))
    change_crop_prob = float(data_cfg.get("change_crop_prob", 0.65))
    balanced_sampling = bool(data_cfg.get("balanced_sampling", False))
    change_sample_ratio = float(data_cfg.get("change_sample_ratio", 0.65))
    # Config threshold is typically 128 ("0 or 255 -> 0 or 1"); subtract 1 so > threshold includes 128.
    binary_threshold = int(data_cfg.get("binary_threshold", 128)) - 1

    pin_memory = torch.cuda.is_available()
    loader_kwargs = dict(
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=_worker_init_fn,
    )
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    train_transforms = get_transforms("train", aug_cfg=aug_cfg, patch_size=patch_size)
    val_transforms = get_transforms("val", aug_cfg=aug_cfg, patch_size=patch_size)

    specs = _parse_dataset_entries(data_cfg)
    train_datasets = []
    train_weights = []
    val_datasets = []

    for spec in specs:
        train_ds = DualAugmentationDataset(
            root_dir=spec["path"],
            split="train",
            transforms=train_transforms,
            return_raw=False,
            online_crop=online_crop,
            patch_size=patch_size,
            crops_per_image=crops_per_image,
            change_crop_prob=change_crop_prob,
            binary_threshold=binary_threshold,
            dataset_name=spec["name"],
        )
        if len(train_ds) == 0:
            raise RuntimeError(f"Training set is empty: {train_ds.a_dir}")
        train_datasets.append(train_ds)
        train_weights.append(spec["weight"])

        val_a = os.path.join(spec["path"], "val", "A")
        if os.path.isdir(val_a):
            val_ds = DualAugmentationDataset(
                root_dir=spec["path"],
                split="val",
                transforms=val_transforms,
                return_raw=True,
                online_crop=False,
                patch_size=patch_size,
                binary_threshold=binary_threshold,
                dataset_name=spec["name"],
            )
            if len(val_ds) > 0:
                val_datasets.append(val_ds)

    if len(val_datasets) == 0:
        raise RuntimeError(f"Validation set is empty under configured datasets: {[s['path'] for s in specs]}")

    train_dataset = train_datasets[0] if len(train_datasets) == 1 else ConcatDataset(train_datasets)
    val_dataset = val_datasets[0] if len(val_datasets) == 1 else ConcatDataset(val_datasets)

    sampler = None
    shuffle = True
    if balanced_sampling or any(w != 1.0 for w in train_weights):
        sampler = _build_balanced_sampler(train_datasets, train_weights, change_sample_ratio)
        shuffle = False

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        # drop_last avoids BatchNorm crashing on a final batch of size 1,
        # but must not drop the *only* batch on tiny datasets.
        drop_last=len(train_dataset) > batch_size,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

    return train_loader, val_loader
