from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from instruction_focus_sam.action_evaluation import evaluate_prompt_actions
from instruction_focus_sam.alignment import LinearTextProjector
from instruction_focus_sam.alignment_training import load_projector_npz
from instruction_focus_sam.batch_summary import summarize_rows
from instruction_focus_sam.focus import build_focus_map, focus_statistics
from instruction_focus_sam.local_models import LocalModelRegistry
from instruction_focus_sam.manager import RuleBasedManager, load_centroid_manager_json
from instruction_focus_sam.manager_features import build_mixed_manager_features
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
from instruction_focus_sam.real_samples import find_kvasir_samples, load_binary_mask, load_rgb_image
from instruction_focus_sam.visualization import save_probe_visualization


DEFAULT_KVASIR_ROOT = Path("C:/Users/10084/Desktop/skill-sam-agent/data/kvasir_seg_raw/Kvasir-SEG")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kvasir-root", type=Path, default=DEFAULT_KVASIR_ROOT)
    parser.add_argument("--max-samples", type=int, default=5)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--instruction", default="polyp")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--visualize-count", type=int, default=3)
    parser.add_argument("--projector-path", type=Path, default=None)
    parser.add_argument("--manager-artifact", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "kvasir_batch_probe")
    args = parser.parse_args()

    registry = LocalModelRegistry.load(PROJECT_ROOT / "configs" / "local_models.json")
    samples = find_kvasir_samples(
        args.kvasir_root,
        max_samples=args.max_samples,
        instruction=args.instruction,
        start_index=args.start_index,
    )
    if not samples:
        raise SystemExit(f"No Kvasir samples found under {args.kvasir_root}")

    text_encoder = OpenClipTextEncoder(
        OpenClipTextEncoderConfig(
            pretrained="laion2b_s34b_b79k",
            checkpoint_path=str(registry.require("open_clip_vit_b32_laion2b").resolve(PROJECT_ROOT)),
            device=args.device,
        )
    )
    dino_extractor = TimmDinoV3DenseFeatureExtractor(
        DinoV3DenseFeatureExtractorConfig(
            pretrained=False,
            checkpoint_path=str(registry.require("dinov3_vit_small").resolve(PROJECT_ROOT)),
            device=args.device,
            image_size=224,
        )
    )
    sam_executor = build_sam_predictor_executor(
        SamPredictorConfig(
            checkpoint_path=str(registry.require("sam_vit_b").resolve(PROJECT_ROOT)),
            model_type="vit_b",
            device=args.device,
        )
    )
    manager = load_centroid_manager_json(args.manager_artifact) if args.manager_artifact is not None else RuleBasedManager()
    pipeline = (
        InstructionFocusSamPipeline(
            manager,
            sam_executor,
            feature_extractor=lambda focus_map, dense_features, threshold: build_mixed_manager_features(
                dense_features=dense_features,
                focus_map=focus_map,
                threshold=threshold,
            ),
        )
        if args.manager_artifact is not None
        else InstructionFocusSamPipeline(manager, sam_executor)
    )
    projector = load_projector_npz(args.projector_path) if args.projector_path is not None else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, sample in enumerate(samples):
        row = _run_sample(
            sample=sample,
            text_encoder=text_encoder,
            dino_extractor=dino_extractor,
            sam_executor=sam_executor,
            pipeline=pipeline,
            projector=projector,
            out_dir=args.out_dir,
            save_visual=index < args.visualize_count,
        )
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))

    summary = summarize_rows(rows)
    summary_path = args.out_dir / "summary.json"
    rows_path = args.out_dir / "rows.jsonl"
    rows_path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"summary_path": str(summary_path), **summary}, indent=2, ensure_ascii=False))


def _run_sample(
    sample,
    text_encoder,
    dino_extractor,
    sam_executor,
    pipeline: InstructionFocusSamPipeline,
    projector,
    out_dir: Path,
    save_visual: bool,
) -> dict:
    image = load_rgb_image(sample.image_path)
    gt_mask = load_binary_mask(sample.mask_path)
    dense = dino_extractor.extract(image)
    text_embedding = text_encoder.encode(sample.instruction)
    if projector is None:
        projected_text = LinearTextProjector(
            input_dim=text_embedding.shape[0],
            output_dim=dense.shape[-1],
        ).project(text_embedding)
    else:
        projected_text = projector.project(text_embedding)
    focus_map = build_focus_map(dense, projected_text)
    result = pipeline.run(image, focus_map, dense_features=dense)
    action_report = evaluate_prompt_actions(image, focus_map, gt_mask, sam_executor)
    figure_path = ""
    if save_visual:
        figure = out_dir / f"{sample.sample_id}_{result.action}_probe.png"
        save_probe_visualization(
            image=image,
            focus_map=focus_map,
            prompt=result.prompt,
            predicted_mask=result.mask,
            gt_mask=gt_mask,
            out_path=figure,
        )
        figure_path = str(figure)

    image_area = int(image.shape[0] * image.shape[1])
    return {
        "sample_id": sample.sample_id,
        "instruction": sample.instruction,
        "manager_action": result.action,
        "oracle_action": action_report.oracle_action,
        "gt_iou": mask_iou(result.mask, gt_mask),
        "action_iou": action_report.action_iou,
        "mask_area_ratio": float(result.mask.sum() / max(image_area, 1)),
        "gt_area_ratio": float(gt_mask.sum() / max(image_area, 1)),
        "predicted_iou": result.predicted_iou,
        "focus_features": focus_statistics(focus_map),
        "figure_path": figure_path,
    }


if __name__ == "__main__":
    main()
