"""Plot curves saved by train.py."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


CSV_PATH = Path("outputs/history.csv")
OUTPUT_PATH = Path("outputs/training_curves.png")


def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"找不到训练记录: {CSV_PATH}")
    history = pd.read_csv(CSV_PATH)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    epochs = history["epoch"]

    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["train_dice"], label="Train")
    axes[1].plot(epochs, history["val_dice"], label="Validation")
    axes[1].set_title("Dice")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1.02)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, history["train_iou"], label="Train")
    axes[2].plot(epochs, history["val_iou"], label="Validation")
    axes[2].set_title("IoU")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylim(0, 1.02)
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=200)
    print(f"曲线已保存到: {OUTPUT_PATH}")
    plt.show()


if __name__ == "__main__":
    main()

