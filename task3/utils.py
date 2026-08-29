from pathlib import Path
import math
import numpy as np
from PIL import Image, ImageDraw
import torch


def xywh2xyxy(box):
    x, y, w, h = box.unbind(-1)
    return torch.stack((x - w / 2, y - h / 2, x + w / 2, y + h / 2), -1)


def box_iou(box1, box2):
    a1, a2 = box1[:, None, :2], box1[:, None, 2:]
    b1, b2 = box2[None, :, :2], box2[None, :, 2:]
    inter = (torch.minimum(a2, b2) - torch.maximum(a1, b1)).clamp(min=0).prod(2)
    area1 = (a2 - a1).clamp(min=0).prod(2)
    area2 = (b2 - b1).clamp(min=0).prod(2)
    return inter / (area1 + area2 - inter + 1e-7)


def ciou_xywh(pred, target):
    p = xywh2xyxy(pred)
    t = xywh2xyxy(target)
    inter = (torch.minimum(p[:, 2:], t[:, 2:]) - torch.maximum(p[:, :2], t[:, :2])).clamp(min=0).prod(1)
    ap = (p[:, 2:] - p[:, :2]).clamp(min=0).prod(1)
    at = (t[:, 2:] - t[:, :2]).clamp(min=0).prod(1)
    union = ap + at - inter + 1e-7
    iou = inter / union
    pc = (p[:, :2] + p[:, 2:]) / 2
    tc = (t[:, :2] + t[:, 2:]) / 2
    center_dist = ((pc - tc) ** 2).sum(1)
    enclose_min = torch.minimum(p[:, :2], t[:, :2])
    enclose_max = torch.maximum(p[:, 2:], t[:, 2:])
    c2 = ((enclose_max - enclose_min) ** 2).sum(1) + 1e-7
    v = (4 / math.pi ** 2) * (torch.atan(t[:, 2] / (t[:, 3] + 1e-7)) - torch.atan(p[:, 2] / (p[:, 3] + 1e-7))) ** 2
    alpha = v / (1 - iou + v + 1e-7)
    return iou - center_dist / c2 - alpha * v


def nms(boxes, scores, iou_threshold=0.45):
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    keep = []
    while order.numel():
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break
        ious = box_iou(boxes[i:i + 1], boxes[order[1:]])[0]
        order = order[1:][ious <= iou_threshold]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def decode_predictions(outputs, anchors, strides, conf_threshold=0.25, iou_threshold=0.45):
    all_results = []
    for b in range(outputs[0].shape[0]):
        boxes_all, scores_all, cls_all = [], [], []
        for i, out in enumerate(outputs):
            _, na, h, w, no = out.shape
            yv, xv = torch.meshgrid(torch.arange(h, device=out.device), torch.arange(w, device=out.device), indexing="ij")
            # p 的形状是 [anchor, grid_y, grid_x, channels]，网格无需额外的 batch 维。
            grid = torch.stack((xv, yv), -1).float()
            p = out[b]
            xy = (p[..., :2].sigmoid() * 2 - 0.5 + grid) * strides[i]
            wh = (p[..., 2:4].sigmoid() * 2).pow(2) * anchors[i].to(out.device)[:, None, None]
            boxes = xywh2xyxy(torch.cat((xy, wh), -1)).view(-1, 4)
            obj = p[..., 4].sigmoid()
            cls_prob = p[..., 5:].sigmoid()
            cls_score, cls_id = cls_prob.max(-1)
            score = (obj * cls_score).view(-1)
            cls_id = cls_id.view(-1)
            keep = score > conf_threshold
            boxes_all.append(boxes[keep])
            scores_all.append(score[keep])
            cls_all.append(cls_id[keep])
        if not boxes_all:
            all_results.append(torch.zeros((0, 6), device=outputs[0].device))
            continue
        boxes, scores, cls_ids = torch.cat(boxes_all), torch.cat(scores_all), torch.cat(cls_all)
        keep = nms(boxes, scores, iou_threshold)
        all_results.append(torch.cat((boxes[keep], scores[keep, None], cls_ids[keep, None].float()), 1))
    return all_results


def draw_detections(path, detections, names, save_path, input_size=640):
    image = Image.open(path).convert("RGB")
    draw = ImageDraw.Draw(image)
    # Undo Letterbox so boxes are drawn in the original image coordinates.
    ratio = min(input_size / image.height, input_size / image.width)
    pad_x = (input_size - image.width * ratio) / 2
    pad_y = (input_size - image.height * ratio) / 2
    for x1, y1, x2, y2, score, cls_id in detections.tolist():
        box = ((x1 - pad_x) / ratio, (y1 - pad_y) / ratio,
               (x2 - pad_x) / ratio, (y2 - pad_y) / ratio)
        text = f"{names[int(cls_id)]}:{score:.2f}"
        draw.rectangle(box, outline=(255, 0, 0), width=3)
        draw.text((box[0], max(0, box[1] - 15)), text, fill=(255, 255, 0))
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    image.save(save_path)


def group_characters(detection, names, y_gap=35):
    if detection.numel() == 0:
        return ""
    rows = []
    for item in detection[detection[:, 1].argsort()].tolist():
        x1, y1, x2, y2, score, cls_id = item
        cy = (y1 + y2) / 2
        placed = False
        for row in rows:
            if abs(cy - row[0]) < y_gap:
                row[1].append(item)
                row[0] = sum((r[1] + r[3]) / 2 for r in row[1]) / len(row[1])
                placed = True
                break
        if not placed:
            rows.append([cy, [item]])
    rows.sort(key=lambda z: z[0])
    return " / ".join("".join(names[int(v[5])] for v in sorted(row[1], key=lambda z: z[0])) for row in rows)
