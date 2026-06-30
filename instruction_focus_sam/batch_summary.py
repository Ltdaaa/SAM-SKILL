from __future__ import annotations

from collections import Counter
from typing import Any, Mapping

import numpy as np


def summarize_rows(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {
            "sample_count": 0,
            "mean_manager_iou": 0.0,
            "mean_oracle_iou": 0.0,
            "manager_oracle_match_rate": 0.0,
            "oracle_action_counts": {},
            "mean_mask_area_ratio": 0.0,
            "mean_gt_area_ratio": 0.0,
        }
    manager_ious = [float(row["gt_iou"]) for row in rows]
    oracle_ious = [
        float(row["action_iou"][row["oracle_action"]])
        for row in rows
    ]
    action_matches = [
        str(row["manager_action"]) == str(row["oracle_action"])
        for row in rows
    ]
    return {
        "sample_count": len(rows),
        "mean_manager_iou": float(np.mean(manager_ious)),
        "mean_oracle_iou": float(np.mean(oracle_ious)),
        "manager_oracle_match_rate": float(np.mean(action_matches)),
        "oracle_action_counts": dict(Counter(str(row["oracle_action"]) for row in rows)),
        "manager_action_counts": dict(Counter(str(row["manager_action"]) for row in rows)),
        "mean_mask_area_ratio": float(np.mean([float(row["mask_area_ratio"]) for row in rows])),
        "mean_gt_area_ratio": float(np.mean([float(row["gt_area_ratio"]) for row in rows])),
    }
