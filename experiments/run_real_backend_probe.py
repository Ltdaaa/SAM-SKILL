from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from instruction_focus_sam.alignment import LinearTextProjector
from instruction_focus_sam.focus import build_focus_map
from instruction_focus_sam.local_models import LocalModelRegistry
from instruction_focus_sam.manager import RuleBasedManager
from instruction_focus_sam.model_adapters import (
    DinoV3DenseFeatureExtractorConfig,
    OpenClipTextEncoder,
    OpenClipTextEncoderConfig,
    SamPredictorConfig,
    TimmDinoV3DenseFeatureExtractor,
    build_sam_predictor_executor,
)
from instruction_focus_sam.pipeline import InstructionFocusSamPipeline


def main() -> None:
    manifest = PROJECT_ROOT / "configs" / "local_models.json"
    registry = LocalModelRegistry.load(manifest)
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[20:44, 20:44, :] = 255
    instruction = "the bright square in the center"

    dino_path = registry.require("dinov3_vit_small").resolve(PROJECT_ROOT)
    dino = TimmDinoV3DenseFeatureExtractor(
        DinoV3DenseFeatureExtractorConfig(
            pretrained=False,
            checkpoint_path=str(dino_path),
            device="cuda",
            image_size=224,
        )
    )
    dense = dino.extract(image)
    clip_path = registry.require("open_clip_vit_b32_laion2b").resolve(PROJECT_ROOT)
    text_embedding = OpenClipTextEncoder(
        OpenClipTextEncoderConfig(
            pretrained="laion2b_s34b_b79k",
            checkpoint_path=str(clip_path),
            device="cuda",
        )
    ).encode(instruction)
    raw_clip_dim = int(text_embedding.shape[0])
    text_embedding = LinearTextProjector(
        input_dim=text_embedding.shape[0],
        output_dim=dense.shape[-1],
    ).project(text_embedding)
    focus_map = build_focus_map(dense, text_embedding)

    sam_path = registry.require("sam_vit_b").resolve(PROJECT_ROOT)
    sam_executor = build_sam_predictor_executor(
        SamPredictorConfig(checkpoint_path=str(sam_path), model_type="vit_b", device="cuda")
    )
    result = InstructionFocusSamPipeline(RuleBasedManager(), sam_executor).run(image, focus_map)

    payload = {
        "action": result.action,
        "prompt": {
            "kind": result.prompt.kind,
            "point": result.prompt.point,
            "box": result.prompt.box,
        },
        "instruction": instruction,
        "dense_shape": dense.shape,
        "raw_clip_text_dim": raw_clip_dim,
        "projected_text_dim": int(text_embedding.shape[0]),
        "mask_area": int(result.mask.sum()),
        "predicted_iou": result.predicted_iou,
        "clip_backend": "open_clip_laion2b" if importlib.util.find_spec("open_clip") else "missing",
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
