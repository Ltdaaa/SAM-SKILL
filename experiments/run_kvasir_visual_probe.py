from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from instruction_focus_sam.alignment import LinearTextProjector
from instruction_focus_sam.action_evaluation import evaluate_prompt_actions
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
from instruction_focus_sam.oracle import mask_iou
from instruction_focus_sam.pipeline import InstructionFocusSamPipeline
from instruction_focus_sam.prompt_skills import build_prompt
from instruction_focus_sam.real_samples import find_kvasir_sample, load_binary_mask, load_rgb_image
from instruction_focus_sam.visualization import save_probe_visualization


DEFAULT_KVASIR_ROOT = Path("C:/Users/10084/Desktop/skill-sam-agent/data/kvasir_seg_raw/Kvasir-SEG")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kvasir-root", type=Path, default=DEFAULT_KVASIR_ROOT)
    parser.add_argument("--instruction", default="polyp")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "kvasir_visual_probe")
    args = parser.parse_args()

    registry = LocalModelRegistry.load(PROJECT_ROOT / "configs" / "local_models.json")
    sample = find_kvasir_sample(args.kvasir_root, instruction=args.instruction)
    image = load_rgb_image(sample.image_path)
    gt_mask = load_binary_mask(sample.mask_path) if sample.mask_path is not None else None

    dense = TimmDinoV3DenseFeatureExtractor(
        DinoV3DenseFeatureExtractorConfig(
            pretrained=False,
            checkpoint_path=str(registry.require("dinov3_vit_small").resolve(PROJECT_ROOT)),
            device=args.device,
            image_size=224,
        )
    ).extract(image)
    text_embedding = OpenClipTextEncoder(
        OpenClipTextEncoderConfig(
            pretrained="laion2b_s34b_b79k",
            checkpoint_path=str(registry.require("open_clip_vit_b32_laion2b").resolve(PROJECT_ROOT)),
            device=args.device,
        )
    ).encode(sample.instruction)
    text_embedding = LinearTextProjector(
        input_dim=text_embedding.shape[0],
        output_dim=dense.shape[-1],
    ).project(text_embedding)
    focus_map = build_focus_map(dense, text_embedding)

    sam_executor = build_sam_predictor_executor(
        SamPredictorConfig(
            checkpoint_path=str(registry.require("sam_vit_b").resolve(PROJECT_ROOT)),
            model_type="vit_b",
            device=args.device,
        )
    )
    result = InstructionFocusSamPipeline(RuleBasedManager(), sam_executor).run(image, focus_map)
    action_report = evaluate_prompt_actions(image, focus_map, gt_mask, sam_executor) if gt_mask is not None else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    figure_path = args.out_dir / f"{sample.sample_id}_{result.action}_probe.png"
    save_probe_visualization(
        image=image,
        focus_map=focus_map,
        prompt=result.prompt,
        predicted_mask=result.mask,
        gt_mask=gt_mask,
        out_path=figure_path,
    )
    oracle_figure_path = ""
    if action_report is not None:
        oracle_result = action_report.results[action_report.oracle_action]
        oracle_figure = args.out_dir / f"{sample.sample_id}_{action_report.oracle_action}_oracle_probe.png"
        save_probe_visualization(
            image=image,
            focus_map=focus_map,
            prompt=build_prompt(action_report.oracle_action, focus_map, image_shape=image.shape[:2]),
            predicted_mask=oracle_result.mask,
            gt_mask=gt_mask,
            out_path=oracle_figure,
        )
        oracle_figure_path = str(oracle_figure)

    payload = {
        "sample_id": sample.sample_id,
        "instruction": sample.instruction,
        "image_path": str(sample.image_path),
        "mask_path": str(sample.mask_path) if sample.mask_path is not None else "",
        "figure_path": str(figure_path),
        "oracle_figure_path": oracle_figure_path,
        "action": result.action,
        "prompt": {
            "kind": result.prompt.kind,
            "point": result.prompt.point,
            "box": result.prompt.box,
        },
        "dense_shape": dense.shape,
        "clip_backend": "open_clip_laion2b",
        "predicted_iou": result.predicted_iou,
        "gt_iou": mask_iou(result.mask, gt_mask) if gt_mask is not None else None,
        "action_iou": action_report.action_iou if action_report is not None else {},
        "oracle_action": action_report.oracle_action if action_report is not None else "",
        "mask_area": int(result.mask.sum()),
        "gt_area": int(gt_mask.sum()) if gt_mask is not None else None,
        "focus_features": dict(result.focus_features),
    }
    summary_path = args.out_dir / f"{sample.sample_id}_{result.action}_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
