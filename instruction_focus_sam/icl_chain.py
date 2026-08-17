from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol

import numpy as np

from .focus import build_focus_map, focus_statistics
from .prompt_skills import build_prompt
from .qwen_icl_manager import IclScoringResult, QwenIclScoringManager
from .sam_executor import SamExecutor
from .two_round_agent_features import build_round2_correction_prompt_from_state, build_round2_state_features
from .two_round_trajectory import merge_prompts


class TextEncoder(Protocol):
    """须与 image_encoder 处于同一嵌入空间（如同一个 open_clip 权重），

    这样文本嵌入才能同时用于 CLIP 图文对齐分数与检索式 ICL 的文本相似度。"""

    def encode(self, instruction: str) -> np.ndarray:
        ...


class ImageEncoder(Protocol):
    def encode(self, image: np.ndarray) -> np.ndarray:
        ...


class DenseFeatureExtractor(Protocol):
    def extract(self, image: np.ndarray) -> np.ndarray:
        ...


# Round-1 选择器：输入 (round1 特征, 指令)，返回 point / box / point_box。
# 与原版流程一致，可由 Qwen 零样本或规则管理器承担，本模块不改动 Round-1。
Round1Selector = Callable[[dict[str, float], str], str]


@dataclass(frozen=True)
class IclChainInputs:
    image: np.ndarray
    instruction: str


@dataclass(frozen=True)
class IclChainResult:
    focus_map: np.ndarray
    round1_action: str
    round2_action: str
    round1_mask: np.ndarray
    final_mask: np.ndarray
    round1_features: dict[str, float]
    round2_features: dict[str, float]
    scoring: IclScoringResult  # 前置规则 bias、Qwen ΔIoU、总分、检索到的样例 id 等
    sam_predicted_iou: float
    clip_alignment: float
    round1_prompt: object
    round2_prompt: object


def run_icl_two_round_chain(
    inputs: IclChainInputs,
    *,
    text_encoder: TextEncoder,
    image_encoder: ImageEncoder,
    dense_extractor: DenseFeatureExtractor,
    round1_selector: Round1Selector,
    icl_manager: QwenIclScoringManager,
    sam_executor: SamExecutor,
    projector=None,
) -> IclChainResult:
    """检索式 ICL + CoT 版两轮分割链路（推理阶段完全不使用 GT-IoU）。

    Round-1 与原版一致：focus map → round1_selector → SAM。
    Round-2 改为：SAM 置信度 + CLIP 对齐度的前置规则给初始分数，
    轨迹库检索相似样例进系统提示词，Qwen 逐动作 CoT 打 ΔIoU，
    总分 = 初始分数 + ΔIoU，取最高执行。
    """
    image = np.asarray(inputs.image)
    dense = dense_extractor.extract(image)
    text_embedding = text_encoder.encode(inputs.instruction)
    projected = _project_text(text_embedding, dense.shape[-1], projector=projector)
    focus_map = build_focus_map(dense, projected)

    # ---- Round 1（与原版一致，不改动） ----
    round1_features = dict(focus_statistics(focus_map))
    round1_action = round1_selector(round1_features, inputs.instruction)
    round1_prompt = build_prompt(round1_action, focus_map, image.shape[:2])
    round1_result = sam_executor.segment(image, round1_prompt)

    # ---- 前置规则双信号：SAM 自带置信度 + CLIP 图文对齐度（无 GT） ----
    image_embedding = image_encoder.encode(image)
    clip_alignment = _cosine_unit(image_embedding, text_embedding)

    # ---- Round 2：检索式 ICL + CoT 打分 ----
    round2_features = build_round2_state_features(focus_map=focus_map, round1_mask=round1_result.mask)
    scoring = icl_manager.select_round2(
        instruction=inputs.instruction,
        state_features=round2_features,
        sam_predicted_iou=float(round1_result.predicted_iou),
        clip_alignment=clip_alignment,
        image_embedding=image_embedding,
        text_embedding=text_embedding,
        round1_action=round1_action,
        round1_prompt_variant=f"{round1_action}_focus",
    )
    round2_action = scoring.selected_action

    if round2_action == "keep":
        round2_prompt = round1_prompt
        final_mask = round1_result.mask
    else:
        correction_prompt = build_round2_correction_prompt_from_state(
            action=round2_action,
            focus_map=focus_map,
            round1_mask=round1_result.mask,
            image_shape=image.shape[:2],
            base_prompt=round1_prompt,
        )
        round2_prompt = merge_prompts(round1_prompt, correction_prompt)
        final_mask = sam_executor.segment(image, round2_prompt).mask

    return IclChainResult(
        focus_map=focus_map,
        round1_action=round1_action,
        round2_action=round2_action,
        round1_mask=round1_result.mask,
        final_mask=final_mask,
        round1_features=round1_features,
        round2_features=round2_features,
        scoring=scoring,
        sam_predicted_iou=float(round1_result.predicted_iou),
        clip_alignment=float(clip_alignment),
        round1_prompt=round1_prompt,
        round2_prompt=round2_prompt,
    )


def _project_text(text_embedding: np.ndarray, output_dim: int, projector=None) -> np.ndarray:
    if projector is not None:
        return projector.project(text_embedding)
    arr = np.asarray(text_embedding, dtype=np.float32).reshape(-1)
    if arr.size == output_dim:
        return arr
    if arr.size > output_dim:
        return arr[:output_dim]
    padded = np.zeros((output_dim,), dtype=np.float32)
    padded[: arr.size] = arr
    return padded


def _cosine_unit(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float32).reshape(-1)
    b = np.asarray(right, dtype=np.float32).reshape(-1)
    if a.size != b.size:
        raise ValueError(f"embedding size mismatch: {a.size} vs {b.size}")
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-8:
        return 0.0
    return float(min(1.0, max(0.0, float(np.dot(a, b) / denom))))
