import argparse
from pathlib import Path
from PIL import Image, ImageDraw


def main(args):
    split_image_dir = Path(args.root) / "images" / args.split
    image_dir = split_image_dir if split_image_dir.exists() else Path(args.root) / "images"
    split_label_dir = Path(args.root) / "labels" / args.split
    label_dir = split_label_dir if split_label_dir.exists() else Path(args.root) / "labels"
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in image_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})[:args.limit]
    for path in files:
        image = Image.open(path).convert("RGB")
        draw = ImageDraw.Draw(image)
        label_path = label_dir / f"{path.stem}.txt"
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                v = line.split()
                if len(v) != 5:
                    continue
                cls, cx, cy, w, h = int(v[0]), *map(float, v[1:])
                x1 = (cx - w / 2) * image.width
                y1 = (cy - h / 2) * image.height
                x2 = (cx + w / 2) * image.width
                y2 = (cy + h / 2) * image.height
                draw.rectangle((x1, y1, x2, y2), outline=(255, 0, 0), width=3)
                draw.text((x1, max(0, y1 - 16)), str(cls), fill=(255, 255, 0))
        image.save(out_dir / path.name)
        print(f"{path} -> {out_dir / path.name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--split", default="train", choices=["train", "val", "test"])
    p.add_argument("--output", default="runs/labels")
    p.add_argument("--limit", type=int, default=20)
    main(p.parse_args())
