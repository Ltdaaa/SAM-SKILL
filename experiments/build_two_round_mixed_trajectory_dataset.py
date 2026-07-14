from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from instruction_focus_sam.alignment import LinearTextProjector
from instruction_focus_sam.alignment_training import load_projector_npz
from instruction_focus_sam.focus import build_focus_map
from instruction_focus_sam.local_models import LocalModelRegistry
from instruction_focus_sam.model_adapters import (
    DinoV3DenseFeatureExtractorConfig,
    OpenClipTextEncoder,
    OpenClipTextEncoderConfig,
    SamPredictorConfig,
    TimmDinoV3DenseFeatureExtractor,
    build_sam_predictor_executor,
)
from instruction_focus_sam.real_samples import (
    SegmentationSample,
    find_isic_raw_samples,
    find_kvasir_samples,
    find_voc_segmentation_samples,
    load_rgb_image,
    load_sample_mask,
)
from instruction_focus_sam.trajectory_dataset import compute_target_meta, generate_standard_prompt_specs
from instruction_focus_sam.two_round_trajectory import (
    CorrectionPromptSpec,
    TwoRoundTrajectoryRecord,
    TwoRoundTrajectoryWriter,
    build_feedback_from_masks,
    build_round2_correction_specs,
    build_round_step_record,
    load_existing_trajectory_ids,
    merge_prompts,
    summarize_two_round_outcome,
)


DEFAULT_KVASIR_ROOT = Path("C:/Users/10084/Desktop/skill-sam-agent/data/kvasir_seg_raw/Kvasir-SEG")
DEFAULT_ISIC_RAW_ROOT = Path("C:/Users/10084/Desktop/skill-sam-agent/data/isic_full_20260523_raw")
DEFAULT_VOC_ROOT = Path("C:/Users/10084/Desktop/VOCdevkit/VOC2012")


def build_two_round_dataset_from_samples(
    *,
    samples: list[SegmentationSample],
    out_dir: Path,
    text_encoder,
    dense_extractor,
    sam_executor,
    sam_executor_cpu=None,
    sam_cpu_fallback_max_side: int = 0,
    visualize_count: int = 3,
    projector=None,
    resume: bool = False,
    gc_interval: int = 25,
) -> None:
    writer = TwoRoundTrajectoryWriter(out_dir)
    writer.write_manifest(
        {
            "dataset_name": "mixed_two_round_trajectory_dataset",
            "version": 1,
            "sample_count": len(samples),
            "visualize_count": int(visualize_count),
        }
    )
    existing_ids = load_existing_trajectory_ids(out_dir) if resume else set()
    preview_budget = int(visualize_count)
    processed_samples = 0

    for sample_index, sample in enumerate(samples, start=1):
        image = load_rgb_image(sample.image_path)
        gt_mask = load_sample_mask(sample)
        dense = dense_extractor.extract(image)
        text_instruction = sample.instruction or _default_instruction(sample)
        active_sam_executor = sam_executor
        if sam_executor_cpu is not None and sam_cpu_fallback_max_side > 0:
            if max(image.shape[0], image.shape[1]) > sam_cpu_fallback_max_side:
                active_sam_executor = sam_executor_cpu

        text_embedding = text_encoder.encode(text_instruction)
        projected = _project_text(text_embedding, dense.shape[-1], projector=projector)
        focus_map = build_focus_map(dense, projected)
        round1_specs = _select_round1_specs(gt_mask, image_shape=image.shape[:2])
        target_meta = compute_target_meta(gt_mask)

        for round1_spec in round1_specs:
            round1_result = active_sam_executor.segment(image, round1_spec.prompt)
            round1_step = build_round_step_record(
                step_index=1,
                action_type=round1_spec.skill_type,
                prompt_variant=round1_spec.prompt_variant,
                prompt=round1_spec.prompt,
                predicted_mask=round1_result.mask,
                gt_mask=gt_mask,
            )
            feedback = build_feedback_from_masks(predicted_mask=round1_result.mask, gt_mask=gt_mask)
            missing_mask = _missing_mask(round1_result.mask, gt_mask)
            extra_mask = _extra_mask(round1_result.mask, gt_mask)
            correction_specs = _select_round2_specs(
                feedback_type=feedback.feedback_type,
                missing_mask=missing_mask,
                extra_mask=extra_mask,
                image_shape=image.shape[:2],
            )
            for correction_spec in correction_specs:
                trajectory_id = _slugify(
                    f"{sample.sample_id}__{text_instruction}__{round1_spec.prompt_variant}__{correction_spec.prompt_variant}"
                )
                if trajectory_id in existing_ids:
                    continue
                round2_prompt = (
                    round1_spec.prompt
                    if correction_spec.action_type == "keep_round1"
                    else merge_prompts(round1_spec.prompt, correction_spec.prompt)
                )
                round2_result = active_sam_executor.segment(image, round2_prompt)
                round2_step = build_round_step_record(
                    step_index=2,
                    action_type=correction_spec.action_type,
                    prompt_variant=correction_spec.prompt_variant,
                    prompt=round2_prompt,
                    predicted_mask=round2_result.mask,
                    gt_mask=gt_mask,
                )
                trajectory = TwoRoundTrajectoryRecord(
                    trajectory_id=trajectory_id,
                    dataset_name=sample.dataset_name or "unknown",
                    image_id=sample.sample_id,
                    image_path=str(sample.image_path),
                    gt_mask_path="" if sample.mask_path is None else str(sample.mask_path),
                    text_instruction=text_instruction,
                    text_template_type="category",
                    target_class=sample.target_class or _infer_target_class(text_instruction),
                    focus_artifact={},
                    target_meta=target_meta,
                    round1_step=round1_step,
                    round2_step=round2_step,
                    feedback={
                        "feedback_type": feedback.feedback_type,
                        "missing_area_ratio": feedback.missing_area_ratio,
                        "extra_area_ratio": feedback.extra_area_ratio,
                        "missing_component_count": feedback.missing_component_count,
                        "extra_component_count": feedback.extra_component_count,
                        "round1_error_summary": feedback.round1_error_summary,
                    },
                    final_outcome=summarize_two_round_outcome(round1_step, round2_step),
                )
                writer.write_trajectory(
                    trajectory=trajectory,
                    focus_map=focus_map,
                    round1_prompt=round1_spec.prompt,
                    round1_mask=round1_result.mask,
                    round2_prompt=round2_prompt,
                    round2_mask=round2_result.mask,
                    image=image,
                    gt_mask=gt_mask,
                    save_preview=preview_budget > 0,
                )
                existing_ids.add(trajectory_id)
                if preview_budget > 0:
                    preview_budget -= 1
                del round2_result
                del round2_step
                del trajectory
                gc.collect()
                _clear_cuda_cache()
            del round1_result
            del round1_step
            del feedback
            del missing_mask
            del extra_mask
            del correction_specs
        if hasattr(active_sam_executor, "reset_image"):
            active_sam_executor.reset_image()
        if sam_executor_cpu is not None and active_sam_executor is not sam_executor and hasattr(sam_executor, "reset_image"):
            sam_executor.reset_image()
        del dense
        del gt_mask
        del image
        del text_embedding
        del projected
        del focus_map
        processed_samples += 1
        if gc_interval > 0 and processed_samples % gc_interval == 0:
            gc.collect()
            _clear_cuda_cache()
        if sample_index % 10 == 0:
            print(f"[two-round-build] processed {sample_index}/{len(samples)} samples; resume={'on' if resume else 'off'}", flush=True)
    writer.rebuild_summary()


def _project_text(text_embedding, output_dim: int, projector=None):
    if projector is not None:
        return projector.project(text_embedding)
    if text_embedding.shape[0] == output_dim:
        return text_embedding
    return LinearTextProjector(input_dim=text_embedding.shape[0], output_dim=output_dim).project(text_embedding)


def _default_instruction(sample: SegmentationSample) -> str:
    if sample.target_class:
        return f"segment the {sample.target_class}"
    return "segment the target object"


def _infer_target_class(text_instruction: str) -> str:
    tokens = text_instruction.strip().split()
    return tokens[-1] if tokens else ""


def _select_round1_specs(gt_mask: np.ndarray, image_shape: tuple[int, int]) -> list:
    specs = generate_standard_prompt_specs(gt_mask, image_shape=image_shape)
    keep = {
        "point_center",
        "box_tight",
        "point_box_center_tight",
        "point_wrong_far",
        "box_wrong",
    }
    return [spec for spec in specs if spec.prompt_variant in keep]


def _select_round2_specs(
    *,
    feedback_type: str,
    missing_mask: np.ndarray,
    extra_mask: np.ndarray,
    image_shape: tuple[int, int],
) -> list[CorrectionPromptSpec]:
    if feedback_type == "already_good":
        return [CorrectionPromptSpec("keep_round1", "keep_round1", _empty_prompt())]
    specs = build_round2_correction_specs(
        feedback_type=feedback_type,
        missing_mask=missing_mask,
        extra_mask=extra_mask,
        image_shape=image_shape,
    )
    return specs[:2]


def _missing_mask(predicted_mask: np.ndarray, gt_mask: np.ndarray) -> np.ndarray:
    pred = np.asarray(predicted_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    return np.logical_and(gt, np.logical_not(pred))


def _extra_mask(predicted_mask: np.ndarray, gt_mask: np.ndarray) -> np.ndarray:
    pred = np.asarray(predicted_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    return np.logical_and(pred, np.logical_not(gt))


def _empty_prompt():
    from instruction_focus_sam.prompt_skills import Prompt

    return Prompt(kind="point")


def _load_samples(args) -> list[SegmentationSample]:
    if args.dataset_type == "kvasir":
        return find_kvasir_samples(
            args.kvasir_root,
            max_samples=args.max_samples,
            start_index=args.start_index,
            instruction="segment the polyp",
        )
    if args.dataset_type == "isic_raw":
        return find_isic_raw_samples(
            args.isic_root,
            max_samples=args.max_samples,
            start_index=args.start_index,
            instruction="segment the skin lesion",
        )
    if args.dataset_type == "voc":
        return find_voc_segmentation_samples(args.voc_root, split=args.voc_split, max_samples=args.max_samples, start_index=args.start_index)
    samples: list[SegmentationSample] = []
    samples.extend(
        find_kvasir_samples(
            args.kvasir_root,
            max_samples=args.max_samples,
            start_index=args.start_index,
            instruction="segment the polyp",
        )
    )
    samples.extend(
        find_isic_raw_samples(
            args.isic_root,
            max_samples=args.max_samples,
            start_index=args.start_index,
            instruction="segment the skin lesion",
        )
    )
    remaining = max(0, args.max_samples - len(samples))
    if remaining > 0:
        samples.extend(find_voc_segmentation_samples(args.voc_root, split=args.voc_split, max_samples=remaining, start_index=args.start_index))
    return samples[: args.max_samples]


def _slugify(text: str) -> str:
    return text.replace(" ", "_").replace("-", "_").replace("/", "_").replace("\\", "_").strip("_")


def _clear_cuda_cache() -> None:
    try:
        import torch
    except ImportError:
        return
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-type", choices=("kvasir", "isic_raw", "voc", "mixed"), default="kvasir")
    parser.add_argument("--max-samples", type=int, default=5)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--visualize-count", type=int, default=3)
    parser.add_argument("--projector-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "mixed_two_round_trajectory_dataset")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--gc-interval", type=int, default=25)
    parser.add_argument("--sam-cpu-fallback-max-side", type=int, default=0)
    parser.add_argument("--kvasir-root", type=Path, default=DEFAULT_KVASIR_ROOT)
    parser.add_argument("--isic-root", type=Path, default=DEFAULT_ISIC_RAW_ROOT)
    parser.add_argument("--voc-root", type=Path, default=DEFAULT_VOC_ROOT)
    parser.add_argument("--voc-split", default="train")
    args = parser.parse_args()

    registry = LocalModelRegistry.load(PROJECT_ROOT / "configs" / "local_models.json")
    samples = _load_samples(args)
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
    sam_executor_cpu = None
    if args.sam_cpu_fallback_max_side > 0 and args.device != "cpu":
        sam_executor_cpu = build_sam_predictor_executor(
            SamPredictorConfig(
                checkpoint_path=str(registry.require("sam_vit_b").resolve(PROJECT_ROOT)),
                model_type="vit_b",
                device="cpu",
            )
        )
    projector = load_projector_npz(args.projector_path) if args.projector_path is not None else None
    build_two_round_dataset_from_samples(
        samples=samples,
        out_dir=args.out_dir,
        text_encoder=text_encoder,
        dense_extractor=dino_extractor,
        sam_executor=sam_executor,
        sam_executor_cpu=sam_executor_cpu,
        sam_cpu_fallback_max_side=args.sam_cpu_fallback_max_side,
        visualize_count=args.visualize_count,
        projector=projector,
        resume=args.resume,
        gc_interval=args.gc_interval,
    )


if __name__ == "__main__":
    main()
