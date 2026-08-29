from __future__ import annotations

import random
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def collect_pairs(data_root: str | Path) -> List[Tuple[Path, Path]]:
    """Collect image/label pairs from camera_*_images and camera_*_labels."""
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"数据集目录不存在: {root}")

    pairs: List[Tuple[Path, Path]] = []
    image_dirs = sorted(root.glob("camera_*_images"))
    if not image_dirs:
        raise FileNotFoundError(f"未找到 camera_*_images 目录: {root}")

    for image_dir in image_dirs:
        camera_name = image_dir.name.removesuffix("_images")
        label_dir = root / f"{camera_name}_labels"
        if not label_dir.is_dir():
            print(f"警告：找不到标签目录，跳过 {image_dir}: {label_dir}")
            continue

        for image_path in sorted(image_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            label_path = label_dir / f"{image_path.stem}_label.png"
            if not label_path.exists():
                # A fallback helps with datasets where labels keep the same stem.
                alternatives = [label_dir / f"{image_path.stem}.png", label_dir / f"{image_path.stem}.jpg"]
                label_path = next((p for p in alternatives if p.exists()), label_path)
            if label_path.exists():
                pairs.append((image_path, label_path))
            else:
                print(f"警告：找不到对应标签，跳过 {image_path.name}")

    if not pairs:
        raise RuntimeError("没有找到有效的图像-标签配对，请检查目录和文件名。")
    return pairs


def split_pairs(
    pairs: Sequence[Tuple[Path, Path]],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Tuple[Path, Path]], List[Tuple[Path, Path]], List[Tuple[Path, Path]]]:
    """Deterministically split pairs into train/validation/test sets."""
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio 和 test_ratio 必须非负，且两者之和小于 1。")
    items = list(pairs)
    rng = random.Random(seed)
    rng.shuffle(items)
    n = len(items)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    test = items[:n_test]
    val = items[n_test : n_test + n_val]
    train = items[n_test + n_val :]
    # Ensure very small datasets still have a usable validation set.
    if not val and len(train) > 1:
        val.append(train.pop())
    return train, val, test


class SteelSegmentationDataset(Dataset):
    def __init__(
        self,
        pairs: Sequence[Tuple[Path, Path]],
        image_size: Tuple[int, int] = (1024, 512),
        augment: bool = False,
    ) -> None:
        self.pairs = list(pairs)
        self.width, self.height = image_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int):
        image_path, mask_path = self.pairs[index]
        image = Image.open(image_path).convert("L")
        mask = Image.open(mask_path).convert("L")

        if image.size != mask.size:
            raise ValueError(f"图像和标签尺寸不一致: {image_path.name}, {image.size} vs {mask.size}")

        image = image.resize((self.width, self.height), Image.Resampling.BILINEAR)
        mask = mask.resize((self.width, self.height), Image.Resampling.NEAREST)

        if self.augment:
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < 0.2:
                image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            if random.random() < 0.3:
                image = ImageEnhance.Contrast(image).enhance(random.uniform(0.85, 1.15))

        image_array = np.asarray(image, dtype=np.float32) / 255.0
        mask_array = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.float32)

        # Normalize grayscale input to approximately [-1, 1].
        image_tensor = torch.from_numpy(image_array).unsqueeze(0)
        image_tensor = (image_tensor - 0.5) / 0.5
        mask_tensor = torch.from_numpy(mask_array).unsqueeze(0)
        return image_tensor, mask_tensor

