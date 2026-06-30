from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from instruction_focus_sam.oracle import best_oracle_action, mask_iou
from instruction_focus_sam.prompt_skills import build_prompt
from instruction_focus_sam.sam_executor import MockSamExecutor


def main() -> None:
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    focus_map = np.zeros((8, 8), dtype=np.float32)
    focus_map[2:5, 3:6] = 1.0

    gt_mask = np.zeros((80, 80), dtype=bool)
    gt_mask[20:50, 30:60] = True

    executor = MockSamExecutor()
    scores = {}
    for action in ("point", "box", "point_box"):
        prompt = build_prompt(action, focus_map, image_shape=image.shape[:2])
        pred = executor.segment(image, prompt).mask
        scores[action] = mask_iou(pred, gt_mask)

    payload = {
        "action_iou": scores,
        "oracle_action": best_oracle_action(scores),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
