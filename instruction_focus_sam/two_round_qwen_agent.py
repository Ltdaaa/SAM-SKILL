from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .manager import RuleBasedManager
from .prompt_skills import Prompt
from .qwen_manager import QwenBackend
from .qwen_prompting import DEFAULT_QWEN_ACTION_SYSTEM_PROMPT, parse_qwen_action
from .qwen_trajectory_sft import (
    ROUND1_ACTIONS,
    ROUND2_ACTIONS,
    build_round1_prompt_text,
    build_round2_prompt_text,
)
from .two_round_agent_features import build_round2_correction_prompt_from_state


@dataclass
class TwoRoundQwenAgent:
    backend: QwenBackend
    round1_fallback: Any = field(default_factory=RuleBasedManager)
    system_prompt: str = DEFAULT_QWEN_ACTION_SYSTEM_PROMPT

    def select_round1(self, *, instruction: str, focus_features: dict[str, float]) -> str:
        prompt_text = build_round1_prompt_text(instruction, focus_features)
        response_text = self.backend.generate(system_prompt=self.system_prompt, user_prompt=prompt_text)
        try:
            return parse_qwen_action(response_text, ROUND1_ACTIONS)
        except ValueError:
            return self.round1_fallback.select(focus_features, instruction=instruction)

    def select_round2(
        self,
        *,
        instruction: str,
        round1_action: str,
        round1_prompt_variant: str,
        state_features: dict[str, float],
    ) -> str:
        prompt_text = build_round2_prompt_text(instruction, round1_action, round1_prompt_variant, state_features)
        response_text = self.backend.generate(system_prompt=self.system_prompt, user_prompt=prompt_text)
        try:
            return parse_qwen_action(response_text, ROUND2_ACTIONS)
        except ValueError:
            return self._fallback_round2_action(state_features)

    def build_round2_prompt(
        self,
        *,
        action: str,
        focus_map,
        round1_mask,
        image_shape: tuple[int, int],
        base_prompt: Prompt,
    ) -> Prompt:
        return build_round2_correction_prompt_from_state(
            action=action,
            focus_map=focus_map,
            round1_mask=round1_mask,
            image_shape=image_shape,
            base_prompt=base_prompt,
        )

    @staticmethod
    def _fallback_round2_action(state_features: dict[str, float]) -> str:
        high_focus_outside = float(state_features.get("round1_high_focus_outside_ratio", 0.0))
        low_focus_inside = float(state_features.get("round1_low_focus_inside_ratio", 0.0))
        focus_mask_iou = float(state_features.get("round1_focus_mask_iou", 0.0))
        if high_focus_outside >= 0.35 and low_focus_inside < 0.25:
            return "add_pos_point"
        if low_focus_inside >= 0.30:
            return "add_neg_point"
        if focus_mask_iou < 0.2:
            return "refine_box"
        return "keep"
