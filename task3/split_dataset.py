"""将扁平 YOLO 数据复制为 train/val/test 子目录，并输出类别统计。"""
import argparse
import random
import shutil
from collections import Counter
from pathlib import Path


EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def image_classes(image, label_dir):
    label = label_dir / f"{image.stem}.txt"
    classes = set()
    for line in label.read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if fields:
            classes.add(int(float(fields[0])))
    return classes


def class_counts(paths, label_dir):
    counts = Counter()
    for image in paths:
        label = label_dir / f"{image.stem}.txt"
        if not label.exists():
            continue
        for line in label.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if fields:
                counts[int(float(fields[0]))] += 1
    return counts


def main(args):
    root = Path(args.root)
    image_dir, label_dir = root / "images", root / "labels"
    images = sorted(p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTS)
    if not images:
        raise FileNotFoundError(f"没有找到图片：{image_dir}")
    missing = [p for p in images if not (label_dir / f"{p.stem}.txt").exists()]
    if missing:
        raise FileNotFoundError(f"有 {len(missing)} 张图片缺少同名标签，例如：{missing[0]}")
    rng = random.Random(args.seed)
    rng.shuffle(images)
    n = len(images)
    n_train = max(1, int(n * args.train_ratio))
    n_val = max(1, int(n * args.val_ratio)) if n >= 3 else 0
    if n_train + n_val >= n and n > 1:
        n_val = max(0, n - n_train - 1)
    # 先为 val/test 尽量覆盖每个类别，再按容量填充剩余图片。
    # 这是适合多字符图片的轻量分层策略；若某类别只有一张图片，无法保证每个集合都有它。
    image_cls = {image: image_classes(image, label_dir) for image in images}
    freq = Counter(c for classes in image_cls.values() for c in classes)
    unassigned = set(images)
    groups = {"train": [], "val": [], "test": []}
    for split, capacity in (("val", n_val), ("test", n - n_train - n_val)):
        if capacity <= 0:
            continue
        for cls in sorted(freq, key=lambda c: (freq[c], c)):
            if len(groups[split]) >= capacity or any(cls in image_cls[p] for p in groups[split]):
                continue
            candidates = [p for p in unassigned if cls in image_cls[p]]
            if candidates:
                # 优先选择能够同时覆盖更多尚未覆盖类别的图片。
                chosen = sorted(candidates, key=lambda p: (-len(image_cls[p]), str(p)))[0]
                groups[split].append(chosen)
                unassigned.remove(chosen)
        remaining = list(unassigned)
        rng.shuffle(remaining)
        need = capacity - len(groups[split])
        groups[split].extend(remaining[:need])
        unassigned.difference_update(remaining[:need])
    groups["train"] = list(unassigned)
    rng.shuffle(groups["train"])
    output = Path(args.output)
    for split, paths in groups.items():
        out_images, out_labels = output / "images" / split, output / "labels" / split
        out_images.mkdir(parents=True, exist_ok=True)
        out_labels.mkdir(parents=True, exist_ok=True)
        for image in paths:
            shutil.copy2(image, out_images / image.name)
            shutil.copy2(label_dir / f"{image.stem}.txt", out_labels / f"{image.stem}.txt")
        counts = class_counts(paths, label_dir)
        print(f"{split}: {len(paths)} images, classes={dict(sorted(counts.items()))}")
    print(f"output: {output.resolve()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="扁平数据集根目录，包含 images/ 和 labels/")
    p.add_argument("--output", required=True, help="新的划分数据集目录，建议放在源目录外")
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
