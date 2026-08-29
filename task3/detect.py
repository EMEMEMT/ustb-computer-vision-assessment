import argparse
from pathlib import Path
import yaml
import torch
from PIL import Image
from datasets import letterbox
from models import YOLOv5
from utils import decode_predictions, draw_detections, group_characters
import numpy as np


def main(args):
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=True)
    names = ckpt.get("names", [str(i) for i in range(ckpt["nc"])])
    img_size = int(ckpt.get("img_size", 640))
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = YOLOv5(int(ckpt["nc"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    source = Path(args.source)
    files = [source] if source.is_file() else sorted(p for p in source.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not files:
        raise FileNotFoundError(f"--source 没有找到图片文件：{source}\n请检查路径、文件名和扩展名是否正确。")
    for path in files:
        image = np.asarray(Image.open(path).convert("RGB"))
        inp, _ = letterbox(image, np.zeros((0, 5), dtype=np.float32), img_size)
        tensor = torch.from_numpy(inp).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(tensor)
            det = decode_predictions(outputs, model.detect.anchors, model.detect.stride, args.conf, args.iou)[0].cpu()
        save_path = Path(args.save_dir) / path.name
        draw_detections(path, det, names, save_path, img_size)
        print(f"{path}: {group_characters(det, names)} ({len(det)} objects) -> {save_path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--save-dir", default="predictions")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--cpu", action="store_true")
    main(p.parse_args())
