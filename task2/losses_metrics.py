"""Losses and metrics for binary foreground segmentation."""

import torch


def dice_loss(logits, targets, smooth: float = 1.0):
    probs = torch.sigmoid(logits)
    probs = probs.reshape(-1)
    targets = targets.reshape(-1)
    intersection = (probs * targets).sum()
    dice = (2 * intersection + smooth) / (probs.sum() + targets.sum() + smooth)
    return 1.0 - dice


def combined_loss(logits, targets, bce_weight: float = 1.0, dice_weight: float = 1.0):
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
    return bce_weight * bce + dice_weight * dice_loss(logits, targets)


@torch.no_grad()
def dice_iou(logits, targets, threshold: float = 0.5, smooth: float = 1.0):
    predictions = (torch.sigmoid(logits) >= threshold).float()
    intersection = (predictions * targets).sum(dim=(1, 2, 3))
    pred_area = predictions.sum(dim=(1, 2, 3))
    target_area = targets.sum(dim=(1, 2, 3))
    union = pred_area + target_area - intersection
    dice = ((2 * intersection + smooth) / (pred_area + target_area + smooth)).mean().item()
    iou = ((intersection + smooth) / (union + smooth)).mean().item()
    return dice, iou

