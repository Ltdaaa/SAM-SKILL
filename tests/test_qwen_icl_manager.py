from __future__ import annotations

import numpy as np
import pytest

from instruction_focus_sam.icl_retriever import TrajectoryLibrary
from instruction_focus_sam.pre_rule_bias import PreRuleBiasConfig
from instruction_focus_sam.qwen_icl_manager import QwenIclScoringManager
from instruction_focus_sam.qwen_manager import StaticQwenBackend
from instruction_focus_sam.qwen_prompting import (
    build_cot_scoring_prompt,
    build_cot_system_prompt,
    parse_delta_iou,
)
from instruction_focus_sam.qwen_trajectory_sft import ROUND2_ACTION_GUIDANCE

GUIDANCE = dict(ROUND2_ACTION_GUIDANCE)


class RecordingBackend:
    """记录每次调用的提示词，并按候选动作返回固定 ΔIoU 的测试后端。"""

    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.calls: list[dict[str, str]] = []

    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        self.calls.append({"system_prompt": system_prompt, "user_prompt": user_prompt})
        action = next(
            name for name in self.scores if f"候选动作：{name}" in user_prompt
        )
        return (
            "第一步：当前 mask 漏掉了目标主体。\n"
            f"第二步：{action} 会改变分割范围。\n"
            "第三步：IoU 预计上涨。\n"
            f"ΔIoU: {self.scores[action]}"
        )


def test_parse_delta_iou_reads_explicit_marker() -> None:
    assert parse_delta_iou("分析……\nΔIoU: 0.34") == pytest.approx(0.34)
    assert parse_delta_iou("ΔIoU：-0.20") == pytest.approx(-0.2)
    assert parse_delta_iou('{"delta_iou": 0.5}') == pytest.approx(0.5)


def test_parse_delta_iou_falls_back_to_last_number_and_clips() -> None:
    assert parse_delta_iou("上涨 0.34 左右，最终约 0.40") == pytest.approx(0.40)
    assert parse_delta_iou("ΔIoU: 1.8") == pytest.approx(1.0)
    assert parse_delta_iou("ΔIoU: -1.8") == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        parse_delta_iou("没有数字可解析")


def test_build_cot_system_prompt_embeds_guidance_and_examples() -> None:
    prompt = build_cot_system_prompt(
        action_guidance=GUIDANCE,
        icl_examples_text="# 示范样例1\n文本指令：segment aeroplane",
    )
    assert "keep" in prompt
    assert "前置规则" in prompt
    assert "segment aeroplane" in prompt


def test_build_cot_scoring_prompt_contains_sample_fields() -> None:
    prompt = build_cot_scoring_prompt(
        instruction="segment pizza",
        candidate_action="refine_box",
        action_guidance=GUIDANCE,
        features={"round1_mask_area_ratio": 0.42},
        quality_signals={"sam_predicted_iou": 0.9, "clip_alignment": 0.3},
        action_biases={"keep": 1.0, "refine_box": -0.05},
    )
    assert "segment pizza" in prompt
    assert "候选动作：refine_box" in prompt
    assert "sam_predicted_iou=0.9" in prompt
    assert "keep=+1.00" in prompt


def test_manager_selects_best_total_score_with_bias() -> None:
    backend = RecordingBackend(
        {"keep": 0.0, "add_pos_point": 0.2, "add_neg_point": 0.0, "refine_box": 0.3}
    )
    manager = QwenIclScoringManager(backend=backend)

    result = manager.select_round2(
        instruction="segment pizza",
        state_features={"round1_mask_area_ratio": 0.4},
        sam_predicted_iou=0.95,
        clip_alignment=0.4,
    )

    # keep: 1.0 + 0.0 = 1.00；refine_box: -0.05 + 0.3 = 0.25 → keep 胜出
    assert result.quality.is_high_quality
    assert result.action_biases["keep"] == pytest.approx(1.0)
    assert result.action_biases["refine_box"] == pytest.approx(-0.05)
    assert result.selected_action == "keep"
    assert result.total_scores["refine_box"] == pytest.approx(0.25)
    assert len(backend.calls) == 4


def test_manager_low_quality_no_bias_and_qwen_decides() -> None:
    backend = RecordingBackend(
        {"keep": 0.0, "add_pos_point": 0.2, "add_neg_point": 0.0, "refine_box": 0.3}
    )
    manager = QwenIclScoringManager(backend=backend)

    result = manager.select_round2(
        instruction="segment pizza",
        state_features={"round1_mask_area_ratio": 0.4},
        sam_predicted_iou=0.3,
        clip_alignment=0.1,
    )

    assert not result.quality.is_high_quality
    assert all(value == 0.0 for value in result.action_biases.values())
    assert result.selected_action == "refine_box"


def test_manager_uses_retrieved_examples_in_system_prompt(tmp_path) -> None:
    import json

    row = {
        "trajectory_id": "t1",
        "image_path": "images/t1.jpg",
        "text_instruction": "segment aeroplane",
        "target_class": "aeroplane",
        "round1_step": {"action_type": "box", "iou": 0.4},
        "round2_step": {"action_type": "add_pos_point", "iou": 0.74},
        "feedback": {"feedback_type": "under_segmented"},
        "final_outcome": {"round1_iou": 0.4, "round2_iou": 0.74, "delta_iou": 0.34, "outcome_tag": "improved"},
    }
    (tmp_path / "trajectories.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    library = TrajectoryLibrary.from_jsonl(tmp_path / "trajectories.jsonl")

    backend = RecordingBackend(
        {"keep": 0.0, "add_pos_point": 0.1, "add_neg_point": 0.0, "refine_box": 0.1}
    )
    manager = QwenIclScoringManager(backend=backend, trajectory_library=library)

    result = manager.select_round2(
        instruction="segment aeroplane",
        state_features={"round1_mask_area_ratio": 0.2},
        sam_predicted_iou=0.5,
        clip_alignment=0.3,
    )

    assert result.retrieved_ids == ("t1",)
    assert "segment aeroplane" in backend.calls[0]["system_prompt"]
    assert "示范样例1" in backend.calls[0]["system_prompt"]


def test_manager_marks_failed_parse_and_uses_zero() -> None:
    manager = QwenIclScoringManager(backend=StaticQwenBackend("无法解析的输出"))

    result = manager.select_round2(
        instruction="segment pizza",
        state_features={"round1_mask_area_ratio": 0.4},
        sam_predicted_iou=0.95,
        clip_alignment=0.4,
    )

    assert set(result.failed_actions) == set(result.qwen_delta_ious)
    assert result.selected_action == "keep"  # 全靠前置规则 bias


def test_manager_full_failure_uses_rule_fallback() -> None:
    def fallback(state_features: dict[str, float]) -> str:
        return "add_pos_point"

    manager = QwenIclScoringManager(
        backend=StaticQwenBackend("garbage"),
        fallback_selector=fallback,
    )

    result = manager.select_round2(
        instruction="segment pizza",
        state_features={"round1_high_focus_outside_ratio": 0.5},
        sam_predicted_iou=0.2,
        clip_alignment=0.1,
    )

    assert result.selected_action == "add_pos_point"
