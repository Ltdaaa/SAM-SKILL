from __future__ import annotations

from typing import Mapping

import numpy as np


def best_oracle_action(action_iou: Mapping[str, float]) -> str:
    if not action_iou:
        raise ValueError("action_iou must not be empty")
    priority = {"point_box": 0, "box": 1, "point": 2}
    return max(action_iou, key=lambda action: (float(action_iou[action]), -priority.get(action, 99)))


def mask_iou(predicted: np.ndarray, target: np.ndarray) -> float:
    pred = np.asarray(predicted, dtype=bool)
    gt = np.asarray(target, dtype=bool)
    if pred.shape != gt.shape:
        raise ValueError("predicted and target masks must share shape")
    pred_sum = int(np.count_nonzero(pred))
    gt_sum = int(np.count_nonzero(gt))
    intersection = _count_mask_intersection(pred, gt, pred_sum=pred_sum, gt_sum=gt_sum)
    union = pred_sum + gt_sum - intersection
    if union == 0:
        return 1.0
    return float(intersection / union)


def _count_mask_intersection(pred: np.ndarray, gt: np.ndarray, *, pred_sum: int, gt_sum: int) -> int:
    if pred_sum == 0 or gt_sum == 0:
        return 0
    if pred_sum <= gt_sum:
        return int(np.count_nonzero(gt[pred]))
    return int(np.count_nonzero(pred[gt]))
