from __future__ import annotations

import pytest

from instruction_focus_sam.manager import RuleBasedManager
from instruction_focus_sam.qwen_manager import (
    QwenManager,
    StaticQwenBackend,
    build_qwen_manager_prompt,
    parse_qwen_action,
)


def test_build_qwen_manager_prompt_includes_instruction_and_features() -> None:
    prompt = build_qwen_manager_prompt(
        instruction="a polyp",
        features={"component_count": 2.0, "max_component_area_ratio": 0.18},
    )

    assert "a polyp" in prompt
    assert '"component_count": 2.0' in prompt
    assert '"max_component_area_ratio": 0.18' in prompt
    assert '"action"' in prompt


def test_parse_qwen_action_reads_json_payload() -> None:
    assert parse_qwen_action('{"action":"point_box"}') == "point_box"
    assert parse_qwen_action('```json\n{"action": "box"}\n```') == "box"


def test_qwen_manager_falls_back_when_response_is_invalid() -> None:
    manager = QwenManager(
        backend=StaticQwenBackend("not-a-valid-action"),
        fallback_manager=RuleBasedManager(point_area_cutoff=0.05, box_area_cutoff=0.3),
    )

    action = manager.select(
        {
            "max_component_area_ratio": 0.01,
            "component_count": 1.0,
            "bbox_aspect_ratio": 1.0,
        },
        instruction="a polyp",
    )

    assert action == "point"


def test_qwen_manager_uses_valid_backend_action() -> None:
    manager = QwenManager(backend=StaticQwenBackend('{"action":"box"}'))

    action = manager.select(
        {
            "max_component_area_ratio": 0.01,
            "component_count": 1.0,
            "bbox_aspect_ratio": 1.0,
        },
        instruction="a polyp",
    )

    assert action == "box"


def test_parse_qwen_action_rejects_unknown_action() -> None:
    with pytest.raises(ValueError, match="valid action"):
        parse_qwen_action('{"action":"circle"}')
