from __future__ import annotations

import numpy as np
import pytest

from instruction_focus_sam.icl_chain import IclChainInputs, run_icl_two_round_chain
from instruction_focus_sam.qwen_icl_manager import QwenIclScoringManager
from instruction_focus_sam.sam_executor import MockSamExecutor


class StubTextEncoder:
    def encode(self, instruction: str) -> np.ndarray:
        return np.asarray([1.0, 0.0], dtype=np.float32)


class StubImageEncoder:
    def encode(self, image: np.ndarray) -> np.ndarray:
        return np.asarray([1.0, 0.0], dtype=np.float32)


class StubDenseExtractor:
    def extract(self, image: np.ndarray) -> np.ndarray:
        dense = np.zeros((8, 8, 2), dtype=np.float32)
        dense[..., 0] = 0.1
        dense[2:6, 2:6, 0] = 2.0
        dense[..., 1] = 0.1
        return dense


class CotBackend:
    """按候选动作返回固定 ΔIoU 的 CoT 测试后端。"""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        action = next(name for name in self.scores if f"候选动作：{name}" in user_prompt)
        return f"分析……\nΔIoU: {self.scores[action]}"


def _rule_round1(features: dict[str, float], instruction: str) -> str:
    return "box"


def test_icl_chain_runs_two_rounds_and_reports_scoring() -> None:
    backend = CotBackend({"keep": 0.0, "add_pos_point": 0.1, "add_neg_point": 0.0, "refine_box": 0.2})
    manager = QwenIclScoringManager(backend=backend)
    image = np.zeros((64, 64, 3), dtype=np.uint8)

    result = run_icl_two_round_chain(
        IclChainInputs(image=image, instruction="a polyp"),
        text_encoder=StubTextEncoder(),
        image_encoder=StubImageEncoder(),
        dense_extractor=StubDenseExtractor(),
        round1_selector=_rule_round1,
        icl_manager=manager,
        sam_executor=MockSamExecutor(),
    )

    assert result.round1_action == "box"
    assert result.round2_action in {"keep", "add_pos_point", "add_neg_point", "refine_box"}
    assert result.final_mask.shape == (64, 64)
    assert result.final_mask.dtype == np.bool_
    # 无 GT 质量信号已贯穿链路：SAM 置信度来自 Round-1，CLIP 对齐来自同空间嵌入
    assert 0.0 <= result.sam_predicted_iou <= 1.0
    assert result.clip_alignment == pytest.approx(1.0)
    assert set(result.scoring.total_scores) == {"keep", "add_pos_point", "add_neg_point", "refine_box"}
    # keep 时 final_mask 就是 round1 mask；否则走二次分割
    if result.round2_action == "keep":
        assert np.array_equal(result.final_mask, result.round1_mask)


def test_icl_chain_high_quality_biases_toward_keep() -> None:
    # 所有动作 Qwen 都打 0 分时，高质量信号应让 keep 凭 +1.0 bias 胜出
    backend = CotBackend({"keep": 0.0, "add_pos_point": 0.0, "add_neg_point": 0.0, "refine_box": 0.0})
    manager = QwenIclScoringManager(backend=backend)
    image = np.zeros((64, 64, 3), dtype=np.uint8)

    result = run_icl_two_round_chain(
        IclChainInputs(image=image, instruction="a polyp"),
        text_encoder=StubTextEncoder(),
        image_encoder=StubImageEncoder(),
        dense_extractor=StubDenseExtractor(),
        round1_selector=_rule_round1,
        icl_manager=manager,
        sam_executor=MockSamExecutor(),
    )

    # MockSamExecutor 对整图 box 给较高 predicted_iou，且 CLIP 对齐 = 1.0 → 高质量
    assert result.scoring.quality.is_high_quality
    assert result.scoring.action_biases["keep"] == pytest.approx(1.0)
    assert result.round2_action == "keep"
    assert np.array_equal(result.final_mask, result.round1_mask)
