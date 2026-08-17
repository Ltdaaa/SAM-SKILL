from __future__ import annotations

import pytest

from instruction_focus_sam.pre_rule_bias import (
    PreRuleBiasConfig,
    assess_mask_quality,
    combine_scores,
    compute_action_biases,
    select_best_action,
)

ACTIONS = ("keep", "add_pos_point", "add_neg_point", "refine_box")


def test_high_quality_gives_keep_positive_bias_and_others_negative() -> None:
    assessment = assess_mask_quality(sam_predicted_iou=0.95, clip_alignment=0.4)
    assert assessment.is_high_quality

    biases = compute_action_biases(ACTIONS, assessment=assessment)

    assert biases["keep"] == pytest.approx(1.0)
    assert biases["add_pos_point"] == pytest.approx(-0.05)
    assert biases["add_neg_point"] == pytest.approx(-0.05)
    assert biases["refine_box"] == pytest.approx(-0.05)


def test_low_quality_gives_zero_bias_and_keeps_all_candidates() -> None:
    assessment = assess_mask_quality(sam_predicted_iou=0.3, clip_alignment=0.1)
    assert not assessment.is_high_quality

    biases = compute_action_biases(ACTIONS, assessment=assessment)

    assert set(biases) == set(ACTIONS)
    assert all(value == 0.0 for value in biases.values())


def test_and_fusion_requires_both_signals() -> None:
    # SAM 置信度高但 CLIP 对齐度低 -> 不算高质量
    assessment = assess_mask_quality(sam_predicted_iou=0.95, clip_alignment=0.1)
    assert not assessment.is_high_quality


def test_weighted_fusion_uses_weighted_score() -> None:
    config = PreRuleBiasConfig(fusion="weighted", sam_weight=0.5, weighted_threshold=0.55)
    assessment = assess_mask_quality(sam_predicted_iou=0.9, clip_alignment=0.3, config=config)
    assert assessment.is_high_quality
    assert assessment.quality_score == pytest.approx(0.6)


def test_combine_scores_adds_bias_to_delta_iou() -> None:
    totals = combine_scores(
        {"keep": 0.0, "refine_box": 0.2},
        {"keep": 1.0, "refine_box": -0.05},
    )
    assert totals["keep"] == pytest.approx(1.0)
    assert totals["refine_box"] == pytest.approx(0.15)


def test_select_best_action_picks_highest_total() -> None:
    assert select_best_action({"keep": 0.9, "refine_box": 0.95}) == "refine_box"
    with pytest.raises(ValueError):
        select_best_action({})
