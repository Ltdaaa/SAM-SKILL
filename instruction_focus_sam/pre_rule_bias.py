from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping


@dataclass(frozen=True)
class PreRuleBiasConfig:
    """前置规则配置：无 GT 质量信号 + 动作初始分数。

    线上推理完全不使用真实 GT-IoU；质量判断只用
    SAM 自带 mask 置信度（predicted_iou）与 CLIP 图文对齐相似度双信号。
    """

    keep_bias: float = 1.0
    correction_bias: float = -0.05
    keep_action: str = "keep"
    sam_iou_threshold: float = 0.85
    clip_alignment_threshold: float = 0.25
    # 双信号融合方式："and" 两个都达标才算高质量；"or" 任一达标；"weighted" 加权分达标
    fusion: str = "and"
    sam_weight: float = 0.5  # fusion="weighted" 时 SAM 信号权重，CLIP 权重为 1-sam_weight
    weighted_threshold: float = 0.55


@dataclass(frozen=True)
class QualityAssessment:
    """无 GT 的 mask 质量评估结果。"""

    sam_predicted_iou: float
    clip_alignment: float
    is_high_quality: bool
    quality_score: float  # 融合后的质量分，便于日志与调试


def assess_mask_quality(
    *,
    sam_predicted_iou: float,
    clip_alignment: float,
    config: PreRuleBiasConfig | None = None,
) -> QualityAssessment:
    """用 SAM 置信度 + CLIP 图文对齐度估计 mask 质量是否「已经很高」。"""
    cfg = config or PreRuleBiasConfig()
    sam_score = _clip_unit(sam_predicted_iou)
    clip_score = _clip_unit(clip_alignment)
    sam_ok = sam_score >= cfg.sam_iou_threshold
    clip_ok = clip_score >= cfg.clip_alignment_threshold
    weighted = cfg.sam_weight * sam_score + (1.0 - cfg.sam_weight) * clip_score

    if cfg.fusion == "and":
        high = sam_ok and clip_ok
        quality_score = min(sam_score, clip_score)
    elif cfg.fusion == "or":
        high = sam_ok or clip_ok
        quality_score = max(sam_score, clip_score)
    elif cfg.fusion == "weighted":
        high = weighted >= cfg.weighted_threshold
        quality_score = weighted
    else:
        raise ValueError(f"unknown fusion mode: {cfg.fusion}")

    return QualityAssessment(
        sam_predicted_iou=sam_score,
        clip_alignment=clip_score,
        is_high_quality=bool(high),
        quality_score=float(quality_score),
    )


def compute_action_biases(
    actions: Iterable[str],
    *,
    assessment: QualityAssessment,
    config: PreRuleBiasConfig | None = None,
) -> dict[str, float]:
    """前置打分：质量高 → keep 正向 bias，其余纠错动作负向 bias；否则全部为 0。

    四个候选全部保留，仍然全部交给 Qwen-VL ICL 打分；
    bias 只作为初始分数与 Qwen 的 ΔIoU 相加。
    """
    cfg = config or PreRuleBiasConfig()
    action_names = tuple(str(name) for name in actions)
    if not assessment.is_high_quality:
        return {name: 0.0 for name in action_names}
    return {
        name: float(cfg.keep_bias if name == cfg.keep_action else cfg.correction_bias)
        for name in action_names
    }


def combine_scores(
    qwen_delta_ious: Mapping[str, float],
    action_biases: Mapping[str, float],
) -> dict[str, float]:
    """总分 = 前置规则初始分数 + Qwen 预测 ΔIoU。"""
    return {
        str(action): float(delta) + float(action_biases.get(str(action), 0.0))
        for action, delta in qwen_delta_ious.items()
    }


def select_best_action(total_scores: Mapping[str, float]) -> str:
    """选取总分最高的动作；并列时按动作名排序取第一个，保证可复现。"""
    if not total_scores:
        raise ValueError("total_scores must not be empty")
    return max(sorted(total_scores.items()), key=lambda item: item[1])[0]


def _clip_unit(value: float) -> float:
    return float(min(1.0, max(0.0, float(value))))
