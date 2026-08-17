from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from .icl_retriever import TrajectoryLibrary, format_icl_examples
from .pre_rule_bias import (
    PreRuleBiasConfig,
    QualityAssessment,
    assess_mask_quality,
    combine_scores,
    compute_action_biases,
    select_best_action,
)
from .qwen_manager import QwenBackend
from .qwen_prompting import (
    build_cot_scoring_prompt,
    build_cot_system_prompt,
    parse_delta_iou,
)
from .qwen_trajectory_sft import ROUND2_ACTION_GUIDANCE, ROUND2_ACTIONS


@dataclass(frozen=True)
class IclScoringResult:
    """一轮 ICL 打分的完整结果，便于日志记录与调试。"""

    selected_action: str
    qwen_delta_ious: dict[str, float]
    action_biases: dict[str, float]
    total_scores: dict[str, float]
    quality: QualityAssessment
    retrieved_ids: tuple[str, ...]
    failed_actions: tuple[str, ...]  # 解析失败、使用回退值的动作


@dataclass
class QwenIclScoringManager:
    """检索式 ICL + CoT 的 Round-2 纠错动作打分选择器。

    流程：前置规则（无 GT 双信号）给初始分数 → 轨迹库检索相似样例 →
    CoT 系统提示词 + 单动作打分用户提示词 → Qwen 输出 ΔIoU →
    总分 = 初始分数 + ΔIoU → 取最高。全程无任何训练 / 反向传播。
    """

    backend: QwenBackend
    trajectory_library: TrajectoryLibrary | None = None
    bias_config: PreRuleBiasConfig = field(default_factory=PreRuleBiasConfig)
    actions: tuple[str, ...] = ROUND2_ACTIONS
    action_guidance: Mapping[str, str] = field(
        default_factory=lambda: dict(ROUND2_ACTION_GUIDANCE)
    )
    fallback_selector: Any | None = None  # 全部解析失败时的规则回退

    def select_round2(
        self,
        *,
        instruction: str,
        state_features: Mapping[str, float],
        sam_predicted_iou: float,
        clip_alignment: float,
        image_embedding: np.ndarray | None = None,
        text_embedding: np.ndarray | None = None,
        round1_action: str = "",
        round1_prompt_variant: str = "",
    ) -> IclScoringResult:
        # 1) 前置规则：无 GT 质量评估 → 初始分数
        assessment = assess_mask_quality(
            sam_predicted_iou=sam_predicted_iou,
            clip_alignment=clip_alignment,
            config=self.bias_config,
        )
        biases = compute_action_biases(
            self.actions, assessment=assessment, config=self.bias_config
        )

        # 2) 检索式 ICL：图像 + 文本双路相似度取 Top-K 示范样例
        retrieved: list[Any] = []
        if self.trajectory_library is not None and len(self.trajectory_library) > 0:
            retrieved = self.trajectory_library.retrieve(
                image_embedding=image_embedding,
                text_embedding=text_embedding,
            )
        system_prompt = build_cot_system_prompt(
            action_guidance=self.action_guidance,
            icl_examples_text=format_icl_examples(retrieved),
        )

        # 3) 逐动作 CoT 打分（与原版打分接口一致：一次一个动作一个 ΔIoU）
        quality_signals = {
            "sam_predicted_iou": float(sam_predicted_iou),
            "clip_alignment": float(clip_alignment),
        }
        history = {
            "round1_action": round1_action,
            "round1_prompt_variant": round1_prompt_variant,
        }
        delta_ious: dict[str, float] = {}
        failed: list[str] = []
        for action in self.actions:
            user_prompt = build_cot_scoring_prompt(
                instruction=instruction,
                candidate_action=action,
                action_guidance=self.action_guidance,
                features=state_features,
                quality_signals=quality_signals,
                action_biases=biases,
                stage="round2",
                history=history,
            )
            response_text = self.backend.generate(
                system_prompt=system_prompt, user_prompt=user_prompt
            )
            try:
                delta_ious[action] = parse_delta_iou(response_text)
            except ValueError:
                failed.append(action)
                delta_ious[action] = 0.0

        # 4) 总分 = 初始分数 + ΔIoU，取最高；全挂则规则回退
        totals = combine_scores(delta_ious, biases)
        if len(failed) == len(self.actions) and self.fallback_selector is not None:
            selected = str(self.fallback_selector(dict(state_features)))
        else:
            selected = select_best_action(totals)

        return IclScoringResult(
            selected_action=selected,
            qwen_delta_ious=delta_ious,
            action_biases=biases,
            total_scores=totals,
            quality=assessment,
            retrieved_ids=tuple(item.example.trajectory_id for item in retrieved),
            failed_actions=tuple(failed),
        )
