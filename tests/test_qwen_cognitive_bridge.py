from __future__ import annotations

from instruction_focus_sam.qwen_cognitive_bridge import (
    build_defect_diagnosis_prompt,
    build_domain_enhancement_prompt,
    correction_intent_features,
    parse_correction_intent,
    parse_semantic_enhancement,
)


def test_domain_enhancement_prompt_does_not_include_skill_actions() -> None:
    prompt = build_domain_enhancement_prompt(
        instruction="a polyp",
        dataset_name="kvasir",
        target_class="polyp",
    )

    assert "domain_semantic_enhancement" in prompt
    assert "point_box" not in prompt
    assert "add_pos_point" not in prompt


def test_parse_semantic_enhancement_returns_domain_instruction() -> None:
    enhancement = parse_semantic_enhancement(
        '{"domain":"medical_endoscopy","enhanced_instruction":"a polyp, mucosal lesion","rationale":"medical domain"}',
        fallback_instruction="a polyp",
    )

    assert enhancement.domain == "medical_endoscopy"
    assert "mucosal" in enhancement.enhanced_instruction


def test_defect_diagnosis_prompt_outputs_intent_not_skill() -> None:
    prompt = build_defect_diagnosis_prompt(
        instruction="a polyp",
        round1_action="box",
        state_features={"round1_high_focus_outside_ratio": 0.7},
    )

    assert "mask_defect_diagnosis" in prompt
    assert "suppress_overflow" in prompt
    assert "add_neg_point" not in prompt


def test_correction_intent_features_encode_qwen_strategy_signal() -> None:
    intent = parse_correction_intent(
        '{"defect_type":"over_segmented","intent":"suppress_overflow","confidence":0.82,"rationale":"extra mask"}'
    )
    features = correction_intent_features(intent)

    assert features["qwen_intent_suppress_overflow"] == 1.0
    assert features["qwen_intent_add_foreground_evidence"] == 0.0
    assert features["qwen_intent_confidence"] == 0.82
