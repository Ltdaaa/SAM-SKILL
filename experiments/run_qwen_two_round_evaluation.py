from __future__ import annotations

import argparse
import gc
import json
from collections import Counter
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from instruction_focus_sam.alignment import LinearTextProjector
from instruction_focus_sam.alignment_training import load_projector_npz
from instruction_focus_sam.focus import build_focus_map, focus_statistics
from instruction_focus_sam.local_models import LocalModelRegistry
from instruction_focus_sam.model_adapters import (
    DinoV3DenseFeatureExtractorConfig,
    OpenClipTextEncoder,
    OpenClipTextEncoderConfig,
    SamPredictorConfig,
    TimmDinoV3DenseFeatureExtractor,
    build_sam_predictor_executor,
)
from instruction_focus_sam.oracle import mask_iou
from instruction_focus_sam.prompt_skills import build_prompt
from instruction_focus_sam.qwen_manager import LocalQwenBackendConfig, LocalTransformersQwenBackend
from instruction_focus_sam.real_samples import (
    SegmentationSample,
    find_isic_raw_samples,
    find_kvasir_samples,
    find_voc_segmentation_samples,
    load_rgb_image,
    load_sample_mask,
)
from instruction_focus_sam.two_round_agent_features import build_round2_state_features
from instruction_focus_sam.two_round_qwen_agent import TwoRoundQwenAgent
from instruction_focus_sam.two_round_trajectory import merge_prompts, save_two_round_preview


DEFAULT_KVASIR_ROOT = Path("C:/Users/10084/Desktop/skill-sam-agent/data/kvasir_seg_raw/Kvasir-SEG")
DEFAULT_ISIC_RAW_ROOT = Path("C:/Users/10084/Desktop/skill-sam-agent/data/isic_full_20260523_raw")
DEFAULT_VOC_ROOT = Path("C:/Users/10084/Desktop/skill-sam-agent/data/voc_aug500")


def _project_text(text_embedding, output_dim: int, projector=None):
    if projector is not None:
        return projector.project(text_embedding)
    if text_embedding.shape[0] == output_dim:
        return text_embedding
    return LinearTextProjector(input_dim=text_embedding.shape[0], output_dim=output_dim).project(text_embedding)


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


def evaluate_two_round_dataset(
    *,
    dataset_name: str,
    samples: list[SegmentationSample],
    out_dir: Path,
    text_encoder,
    dense_extractor,
    sam_executor,
    agent: TwoRoundQwenAgent,
    projector=None,
    visualize_count: int = 0,
    gc_interval: int = 25,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for index, sample in enumerate(samples):
        image = load_rgb_image(sample.image_path)
        gt_mask = load_sample_mask(sample)
        dense = dense_extractor.extract(image)
        text_embedding = text_encoder.encode(sample.instruction)
        projected = _project_text(text_embedding, dense.shape[-1], projector=projector)
        focus_map = build_focus_map(dense, projected)

        round1_features = {name: float(value) for name, value in focus_statistics(focus_map).items()}
        round1_action = agent.select_round1(instruction=sample.instruction, focus_features=round1_features)
        round1_prompt = build_prompt(round1_action, focus_map, image.shape[:2])
        round1_result = sam_executor.segment(image, round1_prompt)
        round1_iou = float(mask_iou(round1_result.mask, gt_mask))

        round2_features = build_round2_state_features(focus_map=focus_map, round1_mask=round1_result.mask)
        round2_action = agent.select_round2(
            instruction=sample.instruction,
            round1_action=round1_action,
            round1_prompt_variant=f"{round1_action}_focus",
            state_features=round2_features,
        )
        if round2_action == "keep":
            round2_prompt = round1_prompt
            round2_mask = round1_result.mask
        else:
            correction_prompt = agent.build_round2_prompt(
                action=round2_action,
                focus_map=focus_map,
                round1_mask=round1_result.mask,
                image_shape=image.shape[:2],
                base_prompt=round1_prompt,
            )
            round2_prompt = merge_prompts(round1_prompt, correction_prompt)
            round2_mask = sam_executor.segment(image, round2_prompt).mask
        round2_iou = float(mask_iou(round2_mask, gt_mask))
        row = {
            "dataset_name": dataset_name,
            "sample_id": sample.sample_id,
            "instruction": sample.instruction,
            "round1_action": round1_action,
            "round2_action": round2_action,
            "round1_iou": round1_iou,
            "round2_iou": round2_iou,
            "delta_iou": float(round2_iou - round1_iou),
            "round1_features": round1_features,
            "round2_features": round2_features,
        }
        rows.append(row)
        if index < visualize_count:
            save_two_round_preview(
                image=image,
                focus_map=focus_map,
                round1_prompt=round1_prompt,
                round2_prompt=round2_prompt,
                round1_mask=round1_result.mask,
                round2_mask=round2_mask,
                gt_mask=gt_mask,
                out_path=out_dir / f"{sample.sample_id}_preview.png",
            )
        if hasattr(sam_executor, "reset_image"):
            sam_executor.reset_image()
        if gc_interval > 0 and (index + 1) % gc_interval == 0:
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
    (out_dir / "rows.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )
    summary = {
        "dataset_name": dataset_name,
        "sample_count": len(rows),
        "mean_round1_iou": float(sum(float(row["round1_iou"]) for row in rows) / max(len(rows), 1)),
        "mean_round2_iou": float(sum(float(row["round2_iou"]) for row in rows) / max(len(rows), 1)),
        "improved_rate": float(sum(1 for row in rows if float(row["delta_iou"]) > 1e-6) / max(len(rows), 1)),
        "round1_action_counts": dict(Counter(str(row["round1_action"]) for row in rows)),
        "round2_action_counts": dict(Counter(str(row["round2_action"]) for row in rows)),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=("kvasir", "isic_raw", "voc"), default=("kvasir",))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--qwen-device", default="cpu")
    parser.add_argument("--qwen-model-path", type=Path, default=None)
    parser.add_argument("--qwen-adapter-path", type=Path, default=None)
    parser.add_argument("--projector-path", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "qwen_two_round_eval")
    parser.add_argument("--visualize-count", type=int, default=0)
    parser.add_argument("--gc-interval", type=int, default=25)
    parser.add_argument("--kvasir-root", type=Path, default=DEFAULT_KVASIR_ROOT)
    parser.add_argument("--isic-root", type=Path, default=DEFAULT_ISIC_RAW_ROOT)
    parser.add_argument("--voc-root", type=Path, default=DEFAULT_VOC_ROOT)
    parser.add_argument("--voc-split", default="train")
    parser.add_argument("--kvasir-max-samples", type=int, default=10)
    parser.add_argument("--isic-max-samples", type=int, default=10)
    parser.add_argument("--voc-max-samples", type=int, default=10)
    parser.add_argument("--kvasir-start-index", type=int, default=0)
    parser.add_argument("--isic-start-index", type=int, default=0)
    parser.add_argument("--voc-start-index", type=int, default=0)
    args = parser.parse_args()

    registry = LocalModelRegistry.load(PROJECT_ROOT / "configs" / "local_models.json")
    qwen_model_path = (
        str(args.qwen_model_path)
        if args.qwen_model_path
        else str(registry.require("qwen2_5_7b_instruct").resolve(PROJECT_ROOT))
    )
    text_encoder = OpenClipTextEncoder(
        OpenClipTextEncoderConfig(
            pretrained="laion2b_s34b_b79k",
            checkpoint_path=str(registry.require("open_clip_vit_b32_laion2b").resolve(PROJECT_ROOT)),
            device=args.device,
        )
    )
    dense_extractor = TimmDinoV3DenseFeatureExtractor(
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
    projector = load_projector_npz(args.projector_path) if args.projector_path else None
    backend = LocalTransformersQwenBackend(
        LocalQwenBackendConfig(
            model_path=qwen_model_path,
            adapter_path=None if args.qwen_adapter_path is None else str(args.qwen_adapter_path),
            device=args.qwen_device,
        )
    )
    agent = TwoRoundQwenAgent(backend=backend)
    dataset_samples = _load_dataset_samples(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for dataset_name, samples in dataset_samples.items():
        summaries[dataset_name] = evaluate_two_round_dataset(
            dataset_name=dataset_name,
            samples=samples,
            out_dir=args.out_dir / dataset_name,
            text_encoder=text_encoder,
            dense_extractor=dense_extractor,
            sam_executor=sam_executor,
            agent=agent,
            projector=projector,
            visualize_count=args.visualize_count,
            gc_interval=args.gc_interval,
        )
    (args.out_dir / "all_datasets_summary.json").write_text(
        json.dumps({"datasets": summaries}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps({"out_dir": str(args.out_dir), "datasets": list(summaries)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
