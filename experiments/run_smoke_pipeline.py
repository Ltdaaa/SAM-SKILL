from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from instruction_focus_sam.focus import build_focus_map
from instruction_focus_sam.manager import RuleBasedManager
from instruction_focus_sam.pipeline import InstructionFocusSamPipeline
from instruction_focus_sam.sam_executor import MockSamExecutor


def main() -> None:
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    dense = np.zeros((8, 8, 3), dtype=np.float32)
    dense[2:5, 3:6, 0] = 1.0
    dense[:, :, 1] = 0.1
    text_embedding = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)

    focus_map = build_focus_map(dense, text_embedding)
    pipeline = InstructionFocusSamPipeline(manager=RuleBasedManager(), sam_executor=MockSamExecutor())
    result = pipeline.run(image=image, focus_map=focus_map)

    payload = {
        "action": result.action,
        "prompt": {
            "kind": result.prompt.kind,
            "point": result.prompt.point,
            "box": result.prompt.box,
        },
        "mask_area": int(result.mask.sum()),
        "predicted_iou": result.predicted_iou,
        "stability_score": result.stability_score,
        "focus_features": dict(result.focus_features),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
