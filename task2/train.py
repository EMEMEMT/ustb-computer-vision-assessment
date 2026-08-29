from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import SteelSegmentationDataset, collect_pairs, split_pairs
from losses_metrics import combined_loss, dice_iou
from unet import UNet


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, optimizer, device, scaler, training: bool):
    model.train(training)
    total_loss = total_dice = total_iou = 0.0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, masks in tqdm(loader, leave=False, desc="train" if training else "valid"):
            images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images)
                loss = combined_loss(logits, masks)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            dice, iou = dice_iou(logits, masks)
            total_loss += loss.item() * images.size(0)
            total_dice += dice * images.size(0)
            total_iou += iou * images.size(0)
    n = max(len(loader.dataset), 1)
    return total_loss / n, total_dice / n, total_iou / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="dataset/camera_data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0, help="Windows 下建议先用 0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    pairs = collect_pairs(args.data_root)
    train_pairs, val_pairs, test_pairs = split_pairs(pairs, seed=args.seed)
    print(f"样本总数: {len(pairs)} | 训练: {len(train_pairs)} | 验证: {len(val_pairs)} | 测试: {len(test_pairs)}")

    size = (args.width, args.height)
    train_ds = SteelSegmentationDataset(train_pairs, size, augment=True)
    val_ds = SteelSegmentationDataset(val_pairs, size, augment=False)
    test_ds = SteelSegmentationDataset(test_pairs, size, augment=False)
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.num_workers,
                              pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, args.batch_size, shuffle=False, num_workers=args.num_workers,
                            pin_memory=device.type == "cuda")
    test_loader = DataLoader(test_ds, args.batch_size, shuffle=False, num_workers=args.num_workers,
                             pin_memory=device.type == "cuda")

    model = UNet(in_channels=1, out_channels=1, base_channels=32).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=5, factor=0.5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_dice = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_loss, train_dice, train_iou = run_epoch(model, train_loader, optimizer, device, scaler, True)
        val_loss, val_dice, val_iou = run_epoch(model, val_loader, optimizer, device, scaler, False) if val_ds else (0, 0, 0)
        scheduler.step(val_dice)
        print(f"train loss={train_loss:.4f}, dice={train_dice:.4f}, IoU={train_iou:.4f}")
        print(f"valid loss={val_loss:.4f}, dice={val_dice:.4f}, IoU={val_iou:.4f}")
        history.append([epoch, train_loss, train_dice, train_iou, val_loss, val_dice, val_iou])
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_dice": val_dice,
                        "width": args.width, "height": args.height}, output_dir / "best_unet.pth")
            print(f"已保存最佳模型: {output_dir / 'best_unet.pth'}")

    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "train_dice", "train_iou", "val_loss", "val_dice", "val_iou"])
        writer.writerows(history)
    best_path = output_dir / "best_unet.pth"
    if best_path.exists() and len(test_ds) > 0:
        checkpoint = torch.load(best_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint["model"])
        test_loss, test_dice, test_iou = run_epoch(model, test_loader, optimizer, device, scaler, False)
        print(f"测试集: loss={test_loss:.4f}, dice={test_dice:.4f}, IoU={test_iou:.4f}")
    print(f"训练完成，最佳验证 Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
