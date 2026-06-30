from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from instruction_focus_sam.full_chain import FullChainInputs, run_full_chain
from instruction_focus_sam.local_models import LocalModelRegistry
from instruction_focus_sam.model_adapters import (
    DinoV3DenseFeatureExtractorConfig,
    MissingOptionalDependencyError,
    OpenClipTextEncoder,
    OpenClipTextEncoderConfig,
    TimmDinoV3DenseFeatureExtractor,
)
from instruction_focus_sam.qwen_cognitive_bridge import CorrectionIntent
from instruction_focus_sam.sam_executor import MockSamExecutor
from instruction_focus_sam.visual_executor_agent import VisualExecutorAgent


class StubTextEncoder:
    def encode(self, instruction: str) -> np.ndarray:
        return np.asarray([1.0, 0.0], dtype=np.float32)


class StubDenseExtractor:
    def extract(self, image: np.ndarray) -> np.ndarray:
        dense = np.zeros((8, 8, 2), dtype=np.float32)
        dense[..., 0] = 0.1
        dense[2:6, 2:6, 0] = 2.0
        dense[..., 1] = 0.1
        return dense


def build_frontend(*, device: str, force_mock_frontend: bool):
    if force_mock_frontend:
        return StubTextEncoder(), StubDenseExtractor(), "mock", "forced mock frontend"
    registry = LocalModelRegistry.load(PROJECT_ROOT / "configs" / "local_models.json")
    try:
        text_encoder = OpenClipTextEncoder(
            OpenClipTextEncoderConfig(
                pretrained="laion2b_s34b_b79k",
                checkpoint_path=str(registry.require("open_clip_vit_b32_laion2b").resolve(PROJECT_ROOT)),
                device=device,
            )
        )
        dense_extractor = TimmDinoV3DenseFeatureExtractor(
            DinoV3DenseFeatureExtractorConfig(
                pretrained=False,
                checkpoint_path=str(registry.require("dinov3_vit_small").resolve(PROJECT_ROOT)),
                device=device,
                image_size=224,
            )
        )
        return text_encoder, dense_extractor, "real", ""
    except (MissingOptionalDependencyError, KeyError, FileNotFoundError) as exc:
        return StubTextEncoder(), StubDenseExtractor(), "mock", str(exc)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-dir", type=Path, default=PROJECT_ROOT / "outputs" / "visual_executor_smoke_2026-06-16")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "full_chain_smoke_2026-06-16")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force-mock-frontend", action="store_true")
    parser.add_argument("--instruction", default="a polyp")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    text_encoder, dense_extractor, frontend_type, fallback_reason = build_frontend(
        device=args.device,
        force_mock_frontend=args.force_mock_frontend,
    )
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[16:48, 18:46] = np.asarray([180, 80, 80], dtype=np.uint8)
    try:
        result = run_full_chain(
            FullChainInputs(image=image, instruction=args.instruction),
            text_encoder=text_encoder,
            dense_extractor=dense_extractor,
            visual_agent=VisualExecutorAgent.load(args.policy_dir),
            sam_executor=MockSamExecutor(),
            qwen_intent=CorrectionIntent(
                defect_type="already_good",
                intent="keep_current_mask",
                confidence=1.0,
                rationale="smoke test intent",
            ),
        )
        frontend_mode = frontend_type
    except MissingOptionalDependencyError as exc:
        if frontend_type != "mock":
            text_encoder = StubTextEncoder()
            dense_extractor = StubDenseExtractor()
            result = run_full_chain(
                FullChainInputs(image=image, instruction=args.instruction),
                text_encoder=text_encoder,
                dense_extractor=dense_extractor,
                visual_agent=VisualExecutorAgent.load(args.policy_dir),
                sam_executor=MockSamExecutor(),
                qwen_intent=CorrectionIntent(
                    defect_type="already_good",
                    intent="keep_current_mask",
                    confidence=1.0,
                    rationale="smoke test intent",
                ),
            )
            frontend_mode = "mock"
            fallback_reason = str(exc)
        else:
            raise
    payload = {
        "frontend_type": frontend_mode,
        "fallback_reason": fallback_reason,
        "instruction": args.instruction,
        "focus_shape": list(result.focus_map.shape),
        "round1_action": result.round1_action,
        "round2_action": result.round2_action,
        "round1_mask_area_ratio": float(np.mean(result.round1_mask)),
        "final_mask_area_ratio": float(np.mean(result.final_mask)),
        "round1_features": result.round1_features,
        "round2_features": result.round2_features,
    }
    (args.out_dir / "result.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
