from __future__ import annotations

import numpy as np

from instruction_focus_sam.action_evaluation import evaluate_prompt_actions
from instruction_focus_sam.prompt_skills import Prompt
from instruction_focus_sam.sam_executor import SamResult


def test_evaluate_prompt_actions_returns_iou_and_oracle_action() -> None:
    class FakeExecutor:
        def segment(self, image: np.ndarray, prompt: Prompt) -> SamResult:
            mask = np.zeros((4, 4), dtype=bool)
            if prompt.kind == "point":
                mask[0, 0] = True
            elif prompt.kind == "box":
                mask[:2, :2] = True
            else:
                mask[1:3, 1:3] = True
            return SamResult(mask=mask, predicted_iou=0.5, stability_score=0.5)

    image = np.zeros((4, 4, 3), dtype=np.uint8)
    focus_map = np.ones((2, 2), dtype=np.float32)
    gt_mask = np.zeros((4, 4), dtype=bool)
    gt_mask[1:3, 1:3] = True

    report = evaluate_prompt_actions(image, focus_map, gt_mask, FakeExecutor())

    assert set(report.action_iou) == {"point", "box", "point_box"}
    assert report.oracle_action == "point_box"
    assert report.results["point_box"].mask.shape == (4, 4)
