from pathlib import Path
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def letterbox(image, labels, new_size=640, color=(114, 114, 114)):
    h, w = image.shape[:2]
    r = min(new_size / h, new_size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    image = np.asarray(Image.fromarray(image).resize((nw, nh), Image.BILINEAR))
    dw, dh = new_size - nw, new_size - nh
    left, top = dw // 2, dh // 2
    canvas = np.full((new_size, new_size, 3), color, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = image
    labels = labels.copy()
    if len(labels):
        labels[:, 1] = (labels[:, 1] * w * r + left) / new_size
        labels[:, 2] = (labels[:, 2] * h * r + top) / new_size
        labels[:, 3] = labels[:, 3] * w * r / new_size
        labels[:, 4] = labels[:, 4] * h * r / new_size
    return canvas, labels


def photometric_augment(image):
    """只改变像素，不改变标注框，适合低照度字符图像。"""
    image = image.astype(np.float32) / 255.0
    if random.random() < 0.8:
        contrast = random.uniform(0.75, 1.35)
        brightness = random.uniform(-0.08, 0.08)
        image = image * contrast + brightness
    if random.random() < 0.6:
        gamma = random.uniform(0.7, 1.5)
        image = np.power(np.clip(image, 0.0, 1.0), gamma)
    if random.random() < 0.25:
        noise = np.random.normal(0.0, random.uniform(0.005, 0.025), image.shape).astype(np.float32)
        image = image + noise
    return (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)


class CharacterDataset(Dataset):
    def __init__(self, root, split="train", img_size=640, augment=False, train_ratio=0.8, val_ratio=0.1, nc=None):
        self.root = Path(root)
        split_image_dir = self.root / "images" / split
        split_label_dir = self.root / "labels" / split
        # 同时支持 images/train/... 和 images/*.jpg 两种目录结构。
        self.flat_layout = not split_image_dir.exists()
        self.image_dir = split_image_dir if not self.flat_layout else self.root / "images"
        self.label_dir = split_label_dir if not self.flat_layout else self.root / "labels"
        self.img_size = img_size
        self.augment = augment
        self.nc = nc
        self.images = sorted(p for p in self.image_dir.rglob("*") if p.suffix.lower() in IMG_EXTS)
        if not self.images:
            raise FileNotFoundError(f"没有找到图片: {self.image_dir}")
        if self.flat_layout:
            # 扁平数据没有预先划分时，使用固定顺序切分，保证每次运行一致。
            n = len(self.images)
            n_train = max(1, int(n * train_ratio)) if n > 2 else max(1, n - 1)
            n_val = max(1, int(n * val_ratio)) if n > 3 else (1 if n > 1 else 0)
            if split == "train":
                self.images = self.images[:n_train]
            elif split == "val":
                self.images = self.images[n_train:n_train + n_val] or self.images[:1]
            elif split == "test":
                self.images = self.images[n_train + n_val:] or self.images[-1:]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        path = self.images[index]
        image = np.asarray(Image.open(path).convert("RGB"))
        label_path = self.label_dir / f"{path.stem}.txt"
        rows = []
        if label_path.exists():
            for line_no, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), 1):
                values = line.strip().split()
                if not values:
                    continue
                if len(values) != 5:
                    raise ValueError(f"{label_path}:{line_no} 应有 5 个字段")
                row = [float(v) for v in values]
                if not 0 <= int(row[0]):
                    raise ValueError(f"{label_path}:{line_no} 类别编号不能为负数")
                if self.nc is not None and int(row[0]) >= self.nc:
                    raise ValueError(f"{label_path}:{line_no} 类别 {int(row[0])} 超出 nc={self.nc}，请修正标签或增加类别数")
                if any(v < 0 or v > 1 for v in row[1:]):
                    raise ValueError(f"{label_path}:{line_no} 坐标必须在 0～1 之间")
                rows.append(row)
        labels = np.asarray(rows, dtype=np.float32).reshape(-1, 5)
        image, labels = letterbox(image, labels, self.img_size)
        if self.augment:
            image = photometric_augment(image)
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        labels = torch.from_numpy(labels)
        return image, labels, str(path)


def collate_fn(batch):
    images, labels, paths = zip(*batch)
    targets = []
    for i, label in enumerate(labels):
        if len(label):
            idx = torch.full((len(label), 1), i, dtype=torch.float32)
            targets.append(torch.cat((idx, label), dim=1))
    targets = torch.cat(targets, 0) if targets else torch.zeros((0, 6), dtype=torch.float32)
    return torch.stack(images), targets, list(paths)
