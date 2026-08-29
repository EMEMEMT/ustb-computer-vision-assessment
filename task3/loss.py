import torch
import torch.nn as nn
from utils import ciou_xywh


class YOLOLoss(nn.Module):
    def __init__(self, model, img_size=640, box_gain=0.05, obj_gain=1.0, cls_gain=0.5):
        super().__init__()
        self.nc = model.nc
        self.anchors = model.detect.anchors
        self.strides = model.detect.stride
        self.img_size = img_size
        self.box_gain, self.obj_gain, self.cls_gain = box_gain, obj_gain, cls_gain
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def _assign(self, targets, scale, h, w, device):
        # target: image index, class, cx, cy, width, height; all coordinates are normalized.
        if targets.numel() == 0:
            empty = torch.zeros((0,), dtype=torch.long, device=device)
            return empty, empty, empty, torch.zeros((0, 4), device=device), torch.zeros((0,), device=device), torch.zeros((0,), dtype=torch.long, device=device)
        t = targets.to(device)
        wh = t[:, 4:6] * self.img_size
        all_anchor = self.anchors.to(device).reshape(-1, 2)
        ratio = torch.maximum(wh[:, None, :] / all_anchor[None, :, :], all_anchor[None, :, :] / wh[:, None, :]).amax(2)
        best_global = ratio.argmin(1)
        valid = ratio[torch.arange(len(t), device=device), best_global] < 4.0
        valid &= (best_global // self.anchors.shape[1]) == scale
        t = t[valid]
        best = (best_global[valid] % self.anchors.shape[1])
        gx, gy = t[:, 2] * w, t[:, 3] * h
        gi, gj = gx.long().clamp(0, w - 1), gy.long().clamp(0, h - 1)
        return t[:, 0].long(), best, torch.stack((gi, gj), 1), t[:, 2:6], t[:, 1], valid

    def forward(self, outputs, targets):
        device = outputs[0].device
        lbox = torch.zeros(1, device=device)
        lobj = torch.zeros(1, device=device)
        lcls = torch.zeros(1, device=device)
        for scale, pred in enumerate(outputs):
            bs, na, h, w, _ = pred.shape
            obj_target = torch.zeros((bs, na, h, w), device=device)
            bi, ai, gij, txywh, tcls, _ = self._assign(targets, scale, h, w, device)
            if len(bi):
                pi = pred[bi, ai, gij[:, 1], gij[:, 0]]
                grid_xy = gij[:, [0, 1]].float()
                pred_xy = (pi[:, :2].sigmoid() * 2 - 0.5 + grid_xy) / torch.tensor([w, h], device=device)
                pred_wh = (pi[:, 2:4].sigmoid() * 2).pow(2) * self.anchors[scale].to(device)[ai] / self.img_size
                pred_box = torch.cat((pred_xy, pred_wh), 1)
                target_box = txywh
                iou = ciou_xywh(pred_box, target_box)
                lbox += (1 - iou).mean()
                obj_target[bi, ai, gij[:, 1], gij[:, 0]] = iou.detach().clamp(0, 1)
                target_cls = torch.zeros((len(pi), self.nc), device=device)
                target_cls[torch.arange(len(pi), device=device), tcls.long().clamp(0, self.nc - 1)] = 1.0
                lcls += self.bce(pi[:, 5:], target_cls).mean()
            lobj += self.bce(pred[..., 4], obj_target).mean()
        return self.box_gain * lbox + self.obj_gain * lobj + self.cls_gain * lcls, (lbox.detach(), lobj.detach(), lcls.detach())
