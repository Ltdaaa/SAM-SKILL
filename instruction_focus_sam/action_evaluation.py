from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .manager import ACTION_NAMES
from .oracle import best_oracle_action, mask_iou
from .prompt_skills import build_prompt
from .sam_executor import SamExecutor, SamResult


@dataclass(frozen=True)
class ActionEvaluationReport:
    action_iou: dict[str, float]
    oracle_action: str
    results: dict[str, SamResult]


def evaluate_prompt_actions(
    image: np.ndarray,
    focus_map: np.ndarray,
    gt_mask: np.ndarray,
    sam_executor: SamExecutor,
) -> ActionEvaluationReport:
    scores: dict[str, float] = {}
    results: dict[str, SamResult] = {}
    for action in ACTION_NAMES:
        prompt = build_prompt(action, focus_map, image_shape=image.shape[:2])
        result = sam_executor.segment(image, prompt)
        scores[action] = mask_iou(result.mask, gt_mask)
        results[action] = result
    return ActionEvaluationReport(
        action_iou=scores,
        oracle_action=best_oracle_action(scores),
        results=results,
    )
