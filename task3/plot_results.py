import argparse
from pathlib import Path
import csv
import matplotlib.pyplot as plt


def read_csv(path):
    with Path(path).open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {key: [float(row[key]) for row in rows] for key in rows[0]} if rows else {}


def main(args):
    data = read_csv(args.csv)
    if not data:
        raise ValueError(f"日志为空：{args.csv}")
    epoch = data["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epoch, data["train_loss"], label="train loss")
    axes[0].plot(epoch, data["val_loss"], label="val loss")
    axes[0].set_title("Total loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].plot(epoch, data["box_loss"], label="box")
    axes[1].plot(epoch, data["obj_loss"], label="objectness")
    axes[1].plot(epoch, data["cls_loss"], label="class")
    axes[1].set_title("Loss components")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    output = Path(args.output) if args.output else Path(args.csv).with_name("loss_curves.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    print(f"saved: {output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True, help="训练生成的 results.csv")
    p.add_argument("--output", default=None)
    main(p.parse_args())
