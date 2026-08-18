"""检索式 ICL + CoT 版两轮分割评测（Qwen 不做任何训练 / 反向传播）。

与原 run_qwen_two_round_evaluation.py 的差异：
- 不使用 LoRA adapter（--qwen-adapter-path 已移除）；
- Round-2 决策由 QwenIclScoringManager 承担：前置规则（SAM 置信度 + CLIP 对齐度）
  给初始分数，轨迹库检索相似样例进系统提示词，CoT 四步推理后输出 ΔIoU，
  总分 = 初始分数 + ΔIoU 取最高；
- GT-IoU 仅用于离线评测指标与轨迹库构建，推理链路完全不使用 GT。
"""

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

from instruction_focus_sam.icl_chain import IclChainInputs, run_icl_two_round_chain
from instruction_focus_sam.icl_retriever import RetrievalConfig, TrajectoryLibrary
from instruction_focus_sam.local_models import LocalModelRegistry
from instruction_focus_sam.model_adapters import (
    DinoV3DenseFeatureExtractorConfig,
    SamPredictorConfig,
    TimmDinoV3DenseFeatureExtractor,
    TransformersClipDualEncoder,
    TransformersClipDualEncoderConfig,
    build_sam_predictor_executor,
)
from instruction_focus_sam.oracle import mask_iou
from instruction_focus_sam.pre_rule_bias import PreRuleBiasConfig
from instruction_focus_sam.qwen_icl_manager import QwenIclScoringManager
from instruction_focus_sam.qwen_manager import LocalQwenBackendConfig, LocalTransformersQwenBackend
from instruction_focus_sam.real_samples import (
    SegmentationSample,
    find_isic_raw_samples,
    find_kvasir_samples,
    find_voc_segmentation_samples,
    load_rgb_image,
    load_sample_mask,
)
from instruction_focus_sam.two_round_qwen_agent import TwoRoundQwenAgent
from instruction_focus_sam.two_round_trajectory import save_two_round_preview
from instruction_focus_sam.alignment_training import load_projector_npz


DEFAULT_KVASIR_ROOT = Path("C:/Users/10084/Desktop/skill-sam-agent/data/kvasir_seg_raw/Kvasir-SEG")
DEFAULT_ISIC_RAW_ROOT = Path("C:/Users/10084/Desktop/skill-sam-agent/data/isic_full_20260523_raw")
DEFAULT_VOC_ROOT = Path("C:/Users/10084/Desktop/skill-sam-agent/data/voc_aug500")


class _TextEncoderAdapter:
    """把 CLIP 双塔编码器适配成链路需要的 text_encoder 协议。"""

    def __init__(self, dual: TransformersClipDualEncoder) -> None:
        self._dual = dual

    def encode(self, instruction: str):
        return self._dual.encode_text(instruction)


class _ImageEncoderAdapter:
    """把 CLIP 双塔编码器适配成链路需要的 image_encoder 协议。"""

    def __init__(self, dual: TransformersClipDualEncoder) -> None:
        self._dual = dual

    def encode(self, image):
        return self._dual.encode_image(image)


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


def evaluate_icl_dataset(
    *,
    dataset_name: str,
    samples: list[SegmentationSample],
    out_dir: Path,
    chain_kwargs: dict,
    visualize_count: int = 0,
    gc_interval: int = 25,
) -> dict[str, object]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for index, sample in enumerate(samples):
        image = load_rgb_image(sample.image_path)
        gt_mask = load_sample_mask(sample)

        result = run_icl_two_round_chain(
            IclChainInputs(image=image, instruction=sample.instruction),
            **chain_kwargs,
        )

        # GT 仅用于离线评测指标，不进入推理链路
        round1_iou = float(mask_iou(result.round1_mask, gt_mask))
        round2_iou = float(mask_iou(result.final_mask, gt_mask))
        scoring = result.scoring
        row = {
            "dataset_name": dataset_name,
            "sample_id": sample.sample_id,
            "instruction": sample.instruction,
            "round1_action": result.round1_action,
            "round2_action": result.round2_action,
            "round1_iou": round1_iou,
            "round2_iou": round2_iou,
            "delta_iou": float(round2_iou - round1_iou),
            "sam_predicted_iou": result.sam_predicted_iou,
            "clip_alignment": result.clip_alignment,
            "is_high_quality": scoring.quality.is_high_quality,
            "action_biases": scoring.action_biases,
            "qwen_delta_ious": scoring.qwen_delta_ious,
            "total_scores": scoring.total_scores,
            "retrieved_ids": list(scoring.retrieved_ids),
            "failed_actions": list(scoring.failed_actions),
        }
        rows.append(row)
        if index < visualize_count:
            save_two_round_preview(
                image=image,
                focus_map=result.focus_map,
                round1_prompt=result.round1_prompt,
                round2_prompt=result.round2_prompt,
                round1_mask=result.round1_mask,
                round2_mask=result.final_mask,
                gt_mask=gt_mask,
                out_path=out_dir / f"{sample.sample_id}_preview.png",
            )
        sam_executor = chain_kwargs.get("sam_executor")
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
        "keep_rate": float(sum(1 for row in rows if row["round2_action"] == "keep") / max(len(rows), 1)),
        "high_quality_rate": float(sum(1 for row in rows if row["is_high_quality"]) / max(len(rows), 1)),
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
    parser.add_argument("--projector-path", type=Path, default=None)
    parser.add_argument("--trajectory-library", type=Path, required=True,
                        help="离线构建的两轮轨迹 trajectories.jsonl（含真实 GT-IoU，仅建库用）")
    parser.add_argument("--icl-index-cache", type=Path, default=None,
                        help="检索索引 .npz 缓存路径，存在则直接加载")
    parser.add_argument("--icl-top-k", type=int, default=4)
    parser.add_argument("--icl-image-weight", type=float, default=0.6)
    parser.add_argument("--keep-bias", type=float, default=1.0)
    parser.add_argument("--correction-bias", type=float, default=-0.05)
    parser.add_argument("--sam-iou-threshold", type=float, default=0.85)
    parser.add_argument("--clip-alignment-threshold", type=float, default=0.25)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "icl_two_round_eval")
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
    parser.add_argument("--clip-model-path", type=str, default=None,
                        help="transformers 格式 CLIP 本地目录（图像+文本双塔，同空间嵌入）")
    parser.add_argument("--dinov3-checkpoint", type=str, default=None)
    parser.add_argument("--sam-checkpoint", type=str, default=None)
    args = parser.parse_args()

    # 模型路径：优先命令行参数；缺省时回退 configs/local_models.json 注册表
    registry = None
    registry_path = PROJECT_ROOT / "configs" / "local_models.json"
    if registry_path.exists():
        registry = LocalModelRegistry.load(registry_path)

    def _registry_path(name: str) -> str:
        if registry is None:
            raise FileNotFoundError(
                f"未提供对应命令行参数且注册表不存在，无法解析模型: {name}"
            )
        return str(registry.require(name).resolve(PROJECT_ROOT))

    qwen_model_path = (
        str(args.qwen_model_path) if args.qwen_model_path else _registry_path("qwen2_5_7b_instruct")
    )
    clip_model_path = (
        str(args.clip_model_path) if args.clip_model_path else _registry_path("open_clip_vit_b32_laion2b")
    )
    dinov3_checkpoint = (
        str(args.dinov3_checkpoint) if args.dinov3_checkpoint else _registry_path("dinov3_vit_small")
    )
    sam_checkpoint = str(args.sam_checkpoint) if args.sam_checkpoint else _registry_path("sam_vit_b")

    # CLIP 双塔编码器：图像 / 文本同空间嵌入，
    # 同时服务 focus map、前置规则对齐分数与检索相似度。
    dual_encoder = TransformersClipDualEncoder(
        TransformersClipDualEncoderConfig(model_path=clip_model_path, device=args.device)
    )
    text_encoder = _TextEncoderAdapter(dual_encoder)
    image_encoder = _ImageEncoderAdapter(dual_encoder)
    dense_extractor = TimmDinoV3DenseFeatureExtractor(
        DinoV3DenseFeatureExtractorConfig(
            pretrained=False,
            checkpoint_path=dinov3_checkpoint,
            device=args.device,
            image_size=224,
        )
    )
    sam_executor = build_sam_predictor_executor(
        SamPredictorConfig(
            checkpoint_path=sam_checkpoint,
            model_type="vit_b",
            device=args.device,
        )
    )
    projector = load_projector_npz(args.projector_path) if args.projector_path else None

    # Qwen 纯推理后端：不加载任何 adapter，不做任何训练；
    # CoT 四步推理需要较长输出，max_new_tokens 调到 512
    backend = LocalTransformersQwenBackend(
        LocalQwenBackendConfig(model_path=qwen_model_path, device=args.qwen_device, max_new_tokens=512)
    )

    # 轨迹库 + 检索索引（离线构建阶段可使用 GT-IoU，线上推理只读库）
    library = TrajectoryLibrary.from_jsonl(
        args.trajectory_library,
        config=RetrievalConfig(top_k=args.icl_top_k, image_weight=args.icl_image_weight),
    )
    library.build_index(
        image_embedder=lambda path: image_encoder.encode(load_rgb_image(Path(path))),
        text_embedder=lambda text: text_encoder.encode(text),
        cache_path=args.icl_index_cache,
    )

    # Round-1 保持原版：Qwen 零样本三选一；Round-2 全挂时的规则回退也复用原版逻辑
    qwen_agent = TwoRoundQwenAgent(backend=backend)
    icl_manager = QwenIclScoringManager(
        backend=backend,
        trajectory_library=library,
        bias_config=PreRuleBiasConfig(
            keep_bias=args.keep_bias,
            correction_bias=args.correction_bias,
            sam_iou_threshold=args.sam_iou_threshold,
            clip_alignment_threshold=args.clip_alignment_threshold,
        ),
        fallback_selector=TwoRoundQwenAgent._fallback_round2_action,
    )

    chain_kwargs = {
        "text_encoder": text_encoder,
        "image_encoder": image_encoder,
        "dense_extractor": dense_extractor,
        "round1_selector": lambda features, instruction: qwen_agent.select_round1(
            instruction=instruction, focus_features=features
        ),
        "icl_manager": icl_manager,
        "sam_executor": sam_executor,
        "projector": projector,
    }

    dataset_samples = _load_dataset_samples(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for dataset_name, samples in dataset_samples.items():
        summaries[dataset_name] = evaluate_icl_dataset(
            dataset_name=dataset_name,
            samples=samples,
            out_dir=args.out_dir / dataset_name,
            chain_kwargs=chain_kwargs,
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
