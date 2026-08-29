import argparse
from pathlib import Path
import csv
import yaml
import torch
from torch.utils.data import DataLoader
from datasets import CharacterDataset, collate_fn
from models import YOLOv5
from loss import YOLOLoss


def evaluate_loss(model, loader, criterion, device):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for images, targets, _ in loader:
            outputs = model(images.to(device))
            loss, _ = criterion(outputs, targets)
            total += loss.item()
    return total / max(1, len(loader))


def main(args):
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    root = Path(cfg["path"])
    if not root.is_absolute():
        root = Path(args.config).resolve().parent.parent / root
    device = torch.device("cuda" if cfg.get("device", "auto") == "auto" and torch.cuda.is_available() else (cfg.get("device", "cpu") if cfg.get("device", "auto") != "auto" else "cpu"))
    img_size, nc = int(cfg.get("img_size", 640)), int(cfg["nc"])
    train_set = CharacterDataset(root, "train", img_size, augment=True, train_ratio=float(cfg.get("train_ratio", 0.8)), val_ratio=float(cfg.get("val_ratio", 0.1)), nc=nc)
    val_set = CharacterDataset(root, "val", img_size, augment=False, train_ratio=float(cfg.get("train_ratio", 0.8)), val_ratio=float(cfg.get("val_ratio", 0.1)), nc=nc)
    batch_size = args.batch_size or int(cfg.get("batch_size", 8))
    epochs = args.epochs or int(cfg.get("epochs", 100))
    # 保存实际生效的参数，而不是仅保存配置文件中的默认值。
    cfg["batch_size"] = batch_size
    cfg["epochs"] = epochs
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=int(cfg.get("workers", 2)), collate_fn=collate_fn, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=int(cfg.get("workers", 2)), collate_fn=collate_fn)
    model = YOLOv5(nc).to(device)
    criterion = YOLOLoss(model, img_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr0", 1e-3)), weight_decay=float(cfg.get("weight_decay", 5e-4)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    run_dir = Path(args.project) / args.name
    out_dir = run_dir / "weights"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = run_dir / "results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_loss", "box_loss", "obj_loss", "cls_loss", "lr"])
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    best = float("inf")
    for epoch in range(epochs):
        model.train()
        running = 0.0
        for images, targets, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            outputs = model(images.to(device, non_blocking=True))
            loss, parts = criterion(outputs, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
            running += loss.item()
        scheduler.step()
        val_loss = evaluate_loss(model, val_loader, criterion, device)
        train_loss = running / max(1, len(train_loader))
        lr = optimizer.param_groups[0]["lr"]
        print(f"epoch {epoch + 1}/{epochs} train={train_loss:.4f} val={val_loss:.4f} box={parts[0].item():.4f} obj={parts[1].item():.4f} cls={parts[2].item():.4f}")
        with results_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch + 1, train_loss, val_loss, parts[0].item(), parts[1].item(), parts[2].item(), lr])
        state = {"model": model.state_dict(), "nc": nc, "names": cfg.get("names", [str(i) for i in range(nc)]), "img_size": img_size, "epoch": epoch}
        torch.save(state, out_dir / "last.pt")
        if val_loss < best:
            best = val_loss
            torch.save(state, out_dir / "best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/character.yaml")
    parser.add_argument("--project", default="runs")
    parser.add_argument("--name", default="character")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖配置文件中的训练轮数")
    parser.add_argument("--batch-size", type=int, default=None, help="覆盖配置文件中的 batch size")
    main(parser.parse_args())
