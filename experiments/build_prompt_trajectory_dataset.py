from __future__ import annotations

import argparse
import gc
from pathlib import Path
import sys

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
from instruction_focus_sam.real_samples import SegmentationSample, find_kvasir_samples, load_binary_mask, load_rgb_image
from instruction_focus_sam.real_samples import find_isic_eval_samples, find_isic_raw_samples
from instruction_focus_sam.trajectory_dataset import (
    DatasetArtifacts,
    TrajectoryCaseRecord,
    TrajectoryDatasetWriter,
    build_trial_record,
    compute_target_meta,
    generate_standard_prompt_specs,
    load_existing_case_ids,
    summarize_case_outcome,
)


DEFAULT_KVASIR_ROOT = Path("C:/Users/10084/Desktop/skill-sam-agent/data/kvasir_seg_raw/Kvasir-SEG")
DEFAULT_ISIC_RAW_ROOT = Path("C:/Users/10084/Desktop/skill-sam-agent/data/isic_full_20260523_raw")


def build_dataset_from_samples(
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
    writer = TrajectoryDatasetWriter(out_dir)
    writer.write_manifest(
        {
            "dataset_name": "prompt_trajectory_dataset",
            "version": 1,
            "sample_count": len(samples),
            "visualize_count": visualize_count,
        }
    )

    existing_case_ids = load_existing_case_ids(out_dir) if resume else set()
    preview_budget = int(visualize_count)
    processed_samples = 0
    for sample_index, sample in enumerate(samples, start=1):
        image = load_rgb_image(sample.image_path)
        gt_mask = load_binary_mask(sample.mask_path)
        dense = dense_extractor.extract(image)
        active_sam_executor = sam_executor
        if sam_executor_cpu is not None and sam_cpu_fallback_max_side > 0:
            if max(image.shape[0], image.shape[1]) > sam_cpu_fallback_max_side:
                active_sam_executor = sam_executor_cpu
        wrote_case_for_sample = False

        for template_type, instruction in build_text_templates(gt_mask):
            case_id = _slugify(f"{sample.sample_id}__{template_type}__{instruction}")
            if case_id in existing_case_ids:
                continue
            text_embedding = text_encoder.encode(instruction)
            projected = _project_text(text_embedding, dense.shape[-1], projector=projector)
            focus_map = build_focus_map(dense, projected)
            specs = generate_standard_prompt_specs(gt_mask, image_shape=image.shape[:2])

            trials = []
            trial_masks = {}
            preview_items: list[DatasetArtifacts] = []
            for spec in specs:
                sam_result = active_sam_executor.segment(image, spec.prompt)
                trial = build_trial_record(case_id=case_id, spec=spec, predicted_mask=sam_result.mask, gt_mask=gt_mask)
                trials.append(trial)
                trial_masks[trial.trial_id] = sam_result.mask
                if preview_budget > 0:
                    preview_items.append(
                        DatasetArtifacts(
                            trial_id=trial.trial_id,
                            prompt=spec.prompt,
                            predicted_mask=sam_result.mask,
                        )
                    )
                del sam_result

            outcome = summarize_case_outcome(trials)
            case = TrajectoryCaseRecord(
                case_id=case_id,
                image_id=sample.sample_id,
                image_path=str(sample.image_path),
                gt_mask_path="" if sample.mask_path is None else str(sample.mask_path),
                text_instruction=instruction,
                text_template_type=template_type,
                focus_artifact={},
                target_meta=compute_target_meta(gt_mask),
                trial_ids=[trial.trial_id for trial in trials],
                final_outcome=outcome,
            )
            writer.write_case(
                case=case,
                trials=trials,
                focus_map=focus_map,
                trial_masks=trial_masks,
                preview_items=preview_items,
                image=image,
                gt_mask=gt_mask,
            )
            existing_case_ids.add(case_id)
            wrote_case_for_sample = True
            if preview_items:
                preview_budget -= 1
            del trials
            del trial_masks
            del preview_items
            del outcome
            del case
            del specs
            del focus_map
            del projected
            del text_embedding
            gc.collect()
            _clear_cuda_cache()
        if hasattr(active_sam_executor, "reset_image"):
            active_sam_executor.reset_image()
        if sam_executor_cpu is not None and active_sam_executor is not sam_executor and hasattr(sam_executor, "reset_image"):
            sam_executor.reset_image()
        del dense
        del gt_mask
        del image
        processed_samples += 1
        if gc_interval > 0 and (processed_samples % gc_interval == 0 or wrote_case_for_sample):
            gc.collect()
            _clear_cuda_cache()
        if sample_index % 10 == 0:
            print(
                f"[trajectory-build] processed {sample_index}/{len(samples)} samples; "
                f"resume={'on' if resume else 'off'}",
                flush=True,
            )

    writer.rebuild_summary_from_cases()


def build_text_templates(gt_mask) -> list[tuple[str, str]]:
    meta = compute_target_meta(gt_mask)
    size_label = "small" if meta["gt_area_ratio"] < 0.18 else "large"
    x = meta["centroid_x"] / max(gt_mask.shape[1], 1)
    y = meta["centroid_y"] / max(gt_mask.shape[0], 1)
    vertical = "upper" if y < 0.5 else "lower"
    horizontal = "left" if x < 0.5 else "right"
    return [
        ("category", "a polyp"),
        ("size", f"a {size_label} polyp"),
        ("location", f"the polyp near the {vertical}-{horizontal} region"),
    ]


def _project_text(text_embedding, output_dim: int, projector=None):
    if projector is not None:
        return projector.project(text_embedding)
    if text_embedding.shape[0] == output_dim:
        return text_embedding
    return LinearTextProjector(input_dim=text_embedding.shape[0], output_dim=output_dim).project(text_embedding)


def _slugify(text: str) -> str:
    return (
        text.replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .strip("_")
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-type", choices=("kvasir", "isic_raw", "isic_eval"), default="kvasir")
    parser.add_argument("--dataset-root", type=Path, default=None)
    parser.add_argument("--kvasir-root", type=Path, default=DEFAULT_KVASIR_ROOT)
    parser.add_argument("--max-samples", type=int, default=5)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--visualize-count", type=int, default=3)
    parser.add_argument("--projector-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "prompt_trajectory_dataset")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--gc-interval", type=int, default=25)
    parser.add_argument("--sam-cpu-fallback-max-side", type=int, default=0)
    args = parser.parse_args()

    registry = LocalModelRegistry.load(PROJECT_ROOT / "configs" / "local_models.json")
    dataset_root = args.dataset_root
    if dataset_root is None:
        dataset_root = DEFAULT_ISIC_RAW_ROOT if args.dataset_type == "isic_raw" else args.kvasir_root
        if args.dataset_type == "isic_eval":
            dataset_root = Path("C:/Users/10084/Desktop/skill-sam-agent/data/isic_continual_pseudo_flow/eval_dataset")

    if args.dataset_type == "kvasir":
        samples = find_kvasir_samples(dataset_root, max_samples=args.max_samples, start_index=args.start_index)
    elif args.dataset_type == "isic_raw":
        samples = find_isic_raw_samples(dataset_root, max_samples=args.max_samples, start_index=args.start_index)
    else:
        samples = find_isic_eval_samples(dataset_root, max_samples=args.max_samples, start_index=args.start_index)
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

    build_dataset_from_samples(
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


def _clear_cuda_cache() -> None:
    try:
        import torch
    except ImportError:
        return
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
