from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from unet import UNet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", default="outputs/best_unet.pth")
    parser.add_argument("--output-dir", default="outputs/predictions")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    width, height = checkpoint.get("width", 1024), checkpoint.get("height", 512)
    model = UNet(1, 1, 32).to(device)
    model.load_state_dict(checkpoint["model"] if "model" in checkpoint else checkpoint)
    model.eval()

    original = Image.open(args.image).convert("L")
    resized = original.resize((width, height), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy((array - 0.5) / 0.5).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        probability = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
    mask_small = (probability >= args.threshold).astype(np.uint8) * 255
    mask = Image.fromarray(mask_small).resize(original.size, Image.Resampling.NEAREST)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.image).stem
    mask.save(out_dir / f"{stem}_pred.png")

    # Red overlay makes the predicted steel region easy to inspect.
    gray = np.asarray(original.convert("RGB"), dtype=np.uint8)
    mask_full = np.asarray(mask) > 0
    overlay = gray.copy()
    overlay[mask_full] = (0.55 * overlay[mask_full] + 0.45 * np.array([255, 0, 0])).astype(np.uint8)
    Image.fromarray(overlay).save(out_dir / f"{stem}_overlay.png")
    print(f"已保存: {out_dir / f'{stem}_pred.png'}")
    print(f"已保存: {out_dir / f'{stem}_overlay.png'}")


if __name__ == "__main__":
    main()
