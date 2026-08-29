import argparse
from pathlib import Path
import yaml
import torch
from torch.utils.data import DataLoader
from datasets import CharacterDataset, collate_fn
from models import YOLOv5
from utils import decode_predictions, box_iou, xywh2xyxy


def ap_from_rows(rows, n_gt):
    if n_gt == 0:
        return 0.0, 0.0, 0.0
    rows = sorted(rows, key=lambda x: -x[0])
    tp = torch.tensor([x[1] for x in rows], dtype=torch.float32)
    fp = 1.0 - tp
    recall = torch.cumsum(tp, 0) / n_gt
    precision = torch.cumsum(tp, 0) / (torch.cumsum(tp + fp, 0) + 1e-9)
    mrec = torch.cat((torch.tensor([0.]), recall.cpu(), torch.tensor([1.])))
    mpre = torch.cat((torch.tensor([0.]), precision.cpu(), torch.tensor([0.])))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    ap = ((mrec[1:] - mrec[:-1]) * mpre[1:]).sum().item()
    return precision[-1].item() if len(precision) else 0.0, recall[-1].item() if len(recall) else 0.0, ap


def main(args):
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=True)
    names = ckpt.get("names", cfg.get("names", [str(i) for i in range(ckpt["nc"])]))
    img_size = int(ckpt.get("img_size", cfg.get("img_size", 640)))
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = YOLOv5(int(ckpt["nc"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    root = Path(cfg["path"])
    if not root.is_absolute():
        root = Path(args.config).resolve().parent.parent / root
    dataset = CharacterDataset(root, args.split, img_size, augment=False, train_ratio=float(cfg.get("train_ratio", 0.8)), val_ratio=float(cfg.get("val_ratio", 0.1)), nc=int(ckpt["nc"]))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)
    ap_stats = [[] for _ in names]
    operating_stats = [[] for _ in names]
    gt_count = [0 for _ in names]
    with torch.no_grad():
        for images, targets, _ in loader:
            outputs = model(images.to(device))
            # AP 使用低阈值保留完整的置信度排序；P/R 则使用命令行指定阈值。
            results = decode_predictions(outputs, model.detect.anchors, model.detect.stride, 0.001, args.iou)
            for bi, det in enumerate(results):
                gt = targets[targets[:, 0] == bi]
                if len(gt):
                    for c in gt[:, 1].long().tolist():
                        gt_count[c] += 1
                matched_ap, matched_operating = set(), set()
                gt_boxes = xywh2xyxy(gt[:, 2:6] * img_size) if len(gt) else torch.zeros((0, 4))
                for d in det.cpu():
                    cls = int(d[5].item())
                    candidates = (gt[:, 1].long() == cls).nonzero(as_tuple=False).flatten() if len(gt) else torch.zeros(0, dtype=torch.long)
                    best_iou, best_j = 0.0, -1
                    if len(candidates):
                        ious = box_iou(d[None, :4], gt_boxes[candidates])[0]
                        best_iou, k = ious.max(0)
                        best_j = candidates[k].item()
                    score = float(d[4])
                    is_tp_ap = best_iou >= args.match_iou and best_j not in matched_ap
                    if is_tp_ap:
                        matched_ap.add(best_j)
                    ap_stats[cls].append((score, int(is_tp_ap)))
                    if score >= args.conf:
                        is_tp_operating = best_iou >= args.match_iou and best_j not in matched_operating
                        if is_tp_operating:
                            matched_operating.add(best_j)
                        operating_stats[cls].append((score, int(is_tp_operating)))
    aps = []
    for cls in range(len(names)):
        _, _, ap = ap_from_rows(ap_stats[cls], gt_count[cls])
        op_rows = operating_stats[cls]
        tp_count = sum(x[1] for x in op_rows)
        fp_count = len(op_rows) - tp_count
        p = tp_count / max(1, tp_count + fp_count)
        r = tp_count / max(1, gt_count[cls])
        if gt_count[cls] > 0:
            aps.append(ap)
        print(f"{names[cls]}: P={p:.4f} R={r:.4f} AP@{args.match_iou:.2f}={ap:.4f} gt={gt_count[cls]}")
    print(f"mAP@{args.match_iou:.2f} (有效类别): {sum(aps) / len(aps) if aps else 0.0:.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--config", default="configs/character.yaml")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--match-iou", type=float, default=0.5)
    p.add_argument("--cpu", action="store_true")
    main(p.parse_args())
