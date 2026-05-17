"""
Evaluation Metrics
===================
Các hàm tính metrics đánh giá cho Object Detection, Segmentation, Lane Detection.
"""

import numpy as np
import torch


# =============================================
# Object Detection Metrics
# =============================================

def compute_iou(box1, box2):
    """
    Tính IoU giữa 2 bounding boxes.

    Args:
        box1: [x1, y1, x2, y2]
        box2: [x1, y1, x2, y2]

    Returns:
        float: Intersection over Union.
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / union if union > 0 else 0.0


def compute_ap(recalls, precisions):
    """
    Tính Average Precision (AP) từ precision-recall curve.

    Args:
        recalls: Array recall values.
        precisions: Array precision values.

    Returns:
        float: Average Precision.
    """
    recalls = np.concatenate(([0.0], recalls, [1.0]))
    precisions = np.concatenate(([1.0], precisions, [0.0]))

    # Monotonically decreasing precision
    for i in range(len(precisions) - 2, -1, -1):
        precisions[i] = max(precisions[i], precisions[i + 1])

    # AP = area under PR curve
    indices = np.where(recalls[1:] != recalls[:-1])[0] + 1
    ap = np.sum((recalls[indices] - recalls[indices - 1]) * precisions[indices])

    return ap


# =============================================
# Semantic Segmentation Metrics
# =============================================

def compute_miou(pred, target, num_classes):
    """
    Tính mean Intersection over Union cho segmentation.

    Args:
        pred: Predicted labels (H, W) numpy array.
        target: Ground truth labels (H, W) numpy array.
        num_classes: Số lượng classes.

    Returns:
        tuple: (mIoU, per_class_iou dict)
    """
    ious = {}
    for cls in range(num_classes):
        pred_mask = pred == cls
        target_mask = target == cls

        intersection = np.logical_and(pred_mask, target_mask).sum()
        union = np.logical_or(pred_mask, target_mask).sum()

        if union > 0:
            ious[cls] = intersection / union
        # Skip classes not present in ground truth

    miou = np.mean(list(ious.values())) if ious else 0.0
    return miou, ious


def compute_pixel_accuracy(pred, target):
    """
    Tính pixel accuracy cho segmentation.

    Args:
        pred: Predicted labels (H, W).
        target: Ground truth labels (H, W).

    Returns:
        float: Pixel accuracy.
    """
    correct = (pred == target).sum()
    total = target.size
    return correct / total


def compute_dice(pred, target, num_classes):
    """
    Tính Dice coefficient cho segmentation.

    Args:
        pred: Predicted labels (H, W).
        target: Ground truth labels (H, W).
        num_classes: Số lượng classes.

    Returns:
        float: Mean Dice coefficient.
    """
    dices = []
    for cls in range(num_classes):
        pred_mask = pred == cls
        target_mask = target == cls

        intersection = 2.0 * np.logical_and(pred_mask, target_mask).sum()
        total = pred_mask.sum() + target_mask.sum()

        if total > 0:
            dices.append(intersection / total)

    return np.mean(dices) if dices else 0.0


# =============================================
# Depth Estimation Metrics
# =============================================

def compute_depth_metrics(pred_depth, gt_depth, max_depth=80.0):
    """
    Tính các metrics cho depth estimation.

    Args:
        pred_depth: Predicted depth (H, W) float.
        gt_depth: Ground truth depth (H, W) float.
        max_depth: Khoảng cách tối đa xét.

    Returns:
        dict: Dictionary chứa các metrics.
    """
    mask = (gt_depth > 0) & (gt_depth < max_depth)
    pred = pred_depth[mask]
    gt = gt_depth[mask]

    if len(gt) == 0:
        return {'rmse': 0, 'abs_rel': 0, 'delta_1.25': 0}

    # RMSE
    rmse = np.sqrt(np.mean((pred - gt) ** 2))

    # Absolute Relative Error
    abs_rel = np.mean(np.abs(pred - gt) / gt)

    # Threshold accuracy (δ < 1.25)
    ratio = np.maximum(pred / gt, gt / pred)
    delta_125 = np.mean(ratio < 1.25)

    return {
        'rmse': rmse,
        'abs_rel': abs_rel,
        'delta_1.25': delta_125
    }
