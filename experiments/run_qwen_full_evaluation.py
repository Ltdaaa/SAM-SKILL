from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from instruction_focus_sam.action_evaluation import evaluate_prompt_actions
from instruction_focus_sam.alignment import LinearTextProjector
from instruction_focus_sam.alignment_training import load_projector_npz
from instruction_focus_sam.batch_summary import summarize_rows
from instruction_focus_sam.focus import build_focus_map, focus_statistics
from instruction_focus_sam.local_models import LocalModelRegistry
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
from instruction_focus_sam.qwen_manager import (
    LocalQwenBackendConfig,
    LocalTransformersQwenBackend,
    QwenManager,
)
from instruction_focus_sam.real_samples import (
    SegmentationSample,
    find_isic_raw_samples,
    find_kvasir_samples,
    find_voc_segmentation_samples,
    load_rgb_image,
    load_sample_mask,
)
from instruction_focus_sam.visualization import save_probe_visualization


DEFAULT_KVASIR_ROOT = Path("C:/Users/10084/Desktop/skill-sam-agent/data/kvasir_seg_raw/Kvasir-SEG")
DEFAULT_ISIC_RAW_ROOT = Path("C:/Users/10084/Desktop/skill-sam-agent/data/isic_full_20260523_raw")
DEFAULT_VOC_ROOT = Path("C:/Users/10084/Desktop/skill-sam-agent/data/voc_aug500")


def evaluate_datasets_with_manager(
    *,
    dataset_samples: dict[str, list[SegmentationSample]],
    out_dir: Path,
    text_encoder: Any,
    dense_extractor: Any,
    sam_executor: Any,
    manager: Any,
    projector=None,
    visualize_count: int = 0,
    gc_interval: int = 25,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_order = [name for name, samples in dataset_samples.items() if samples]
    dataset_summaries: dict[str, dict[str, Any]] = {}
    all_rows: list[dict[str, Any]] = []
    preview_budget = int(visualize_count)
    pipeline = InstructionFocusSamPipeline(
        manager=manager,
        sam_executor=sam_executor,
        feature_extractor=lambda focus_map, dense_features, threshold: build_mixed_manager_features(
            dense_features=dense_features,
            focus_map=focus_map,
            threshold=threshold,
        ),
    )
    for dataset_name in dataset_order:
        rows = evaluate_dataset_samples(
            dataset_name=dataset_name,
            samples=dataset_samples[dataset_name],
            out_dir=out_dir / dataset_name,
            text_encoder=text_encoder,
            dense_extractor=dense_extractor,
            sam_executor=sam_executor,
            pipeline=pipeline,
            projector=projector,
            visualize_count=preview_budget,
            gc_interval=gc_interval,
        )
        preview_budget = max(0, preview_budget - len([row for row in rows if row.get("figure_path")]))
        summary = summarize_rows(rows)
        summary["dataset_name"] = dataset_name
        dataset_summaries[dataset_name] = summary
        all_rows.extend(rows)
    overall_summary = {
        "dataset_order": dataset_order,
        "datasets": dataset_summaries,
        "total_sample_count": int(sum(item.get("sample_count", 0) for item in dataset_summaries.values())),
        "overall": summarize_rows(all_rows),
    }
    (out_dir / "all_datasets_summary.json").write_text(
        json.dumps(overall_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return overall_summary


def evaluate_dataset_samples(
    *,
    dataset_name: str,
    samples: list[SegmentationSample],
    out_dir: Path,
    text_encoder: Any,
    dense_extractor: Any,
    sam_executor: Any,
    pipeline: InstructionFocusSamPipeline,
    projector,
    visualize_count: int,
    gc_interval: int,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for index, sample in enumerate(samples):
        row = _run_sample(
            dataset_name=dataset_name,
            sample=sample,
            text_encoder=text_encoder,
            dense_extractor=dense_extractor,
            sam_executor=sam_executor,
            pipeline=pipeline,
            projector=projector,
            out_dir=out_dir,
            save_visual=index < visualize_count,
        )
        rows.append(row)
        if hasattr(sam_executor, "reset_image"):
            sam_executor.reset_image()
        if gc_interval > 0 and (index + 1) % gc_interval == 0:
            gc.collect()
            _clear_cuda_cache()
    (out_dir / "rows.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )
    summary = summarize_rows(rows)
    summary["dataset_name"] = dataset_name
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return rows


def _run_sample(
    *,
    dataset_name: str,
    sample: SegmentationSample,
    text_encoder: Any,
    dense_extractor: Any,
    sam_executor: Any,
    pipeline: InstructionFocusSamPipeline,
    projector,
    out_dir: Path,
    save_visual: bool,
) -> dict[str, Any]:
    image = load_rgb_image(sample.image_path)
    gt_mask = load_sample_mask(sample)
    dense = dense_extractor.extract(image)
    text_embedding = text_encoder.encode(sample.instruction)
    projected_text = _project_text(text_embedding, dense.shape[-1], projector=projector)
    focus_map = build_focus_map(dense, projected_text)
    result = pipeline.run(
        image=image,
        focus_map=focus_map,
        dense_features=dense,
        instruction=sample.instruction,
    )
    action_report = evaluate_prompt_actions(image, focus_map, gt_mask, sam_executor)
    image_area = int(image.shape[0] * image.shape[1])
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
    return {
        "dataset_name": dataset_name,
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


def _project_text(text_embedding, output_dim: int, projector=None):
    if projector is not None:
        return projector.project(text_embedding)
    if text_embedding.shape[0] == output_dim:
        return text_embedding
    return LinearTextProjector(
        input_dim=text_embedding.shape[0],
        output_dim=output_dim,
    ).project(text_embedding)


def _load_dataset_samples(args) -> dict[str, list[SegmentationSample]]:
    dataset_samples: dict[str, list[SegmentationSample]] = {}
    if "kvasir" in args.datasets:
        dataset_samples["kvasir"] = find_kvasir_samples(
            args.kvasir_root,
            max_samples=args.kvasir_max_samples,
            instruction="a polyp",
            start_index=args.kvasir_start_index,
        )
    if "isic_raw" in args.datasets:
        dataset_samples["isic_raw"] = find_isic_raw_samples(
            args.isic_root,
            max_samples=args.isic_max_samples,
            instruction="a lesion",
            start_index=args.isic_start_index,
        )
    if "voc" in args.datasets:
        dataset_samples["voc"] = find_voc_segmentation_samples(
            args.voc_root,
            split=args.voc_split,
            max_samples=args.voc_max_samples,
            start_index=args.voc_start_index,
        )
    return dataset_samples


def _resolve_qwen_model_path(args, registry: LocalModelRegistry) -> str:
    if args.qwen_model_path:
        return str(args.qwen_model_path)
    try:
        return str(registry.require("qwen2_5_7b_instruct").resolve(PROJECT_ROOT))
    except KeyError as exc:
        raise SystemExit(
            "Qwen model path is required. Pass --qwen-model-path or register qwen2_5_7b_instruct in configs/local_models.json."
        ) from exc


def _clear_cuda_cache() -> None:
    try:
        import torch
    except ImportError:
        return
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=("kvasir", "isic_raw", "voc"), default=["kvasir", "isic_raw", "voc"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--qwen-device", default="cpu")
    parser.add_argument("--qwen-model-path", type=Path, default=None)
    parser.add_argument("--visualize-count", type=int, default=3)
    parser.add_argument("--projector-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "qwen_full_evaluation")
    parser.add_argument("--kvasir-root", type=Path, default=DEFAULT_KVASIR_ROOT)
    parser.add_argument("--isic-root", type=Path, default=DEFAULT_ISIC_RAW_ROOT)
    parser.add_argument("--voc-root", type=Path, default=DEFAULT_VOC_ROOT)
    parser.add_argument("--voc-split", default="train")
    parser.add_argument("--kvasir-max-samples", type=int, default=1000)
    parser.add_argument("--isic-max-samples", type=int, default=1000)
    parser.add_argument("--voc-max-samples", type=int, default=500)
    parser.add_argument("--kvasir-start-index", type=int, default=0)
    parser.add_argument("--isic-start-index", type=int, default=0)
    parser.add_argument("--voc-start-index", type=int, default=0)
    parser.add_argument("--gc-interval", type=int, default=25)
    args = parser.parse_args()

    registry = LocalModelRegistry.load(PROJECT_ROOT / "configs" / "local_models.json")
    dataset_samples = _load_dataset_samples(args)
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
    manager = QwenManager(
        backend=LocalTransformersQwenBackend(
            LocalQwenBackendConfig(
                model_path=_resolve_qwen_model_path(args, registry),
                device=args.qwen_device,
            )
        )
    )
    projector = load_projector_npz(args.projector_path) if args.projector_path is not None else None
    summary = evaluate_datasets_with_manager(
        dataset_samples=dataset_samples,
        out_dir=args.out_dir,
        text_encoder=text_encoder,
        dense_extractor=dino_extractor,
        sam_executor=sam_executor,
        manager=manager,
        projector=projector,
        visualize_count=args.visualize_count,
        gc_interval=args.gc_interval,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
