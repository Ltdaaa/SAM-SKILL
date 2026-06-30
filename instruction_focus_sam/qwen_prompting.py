from __future__ import annotations

import json
import re
from typing import Iterable, Mapping


DEFAULT_QWEN_ACTION_SYSTEM_PROMPT = (
    "You are a prompt-skill scheduler for SAM segmentation. "
    "Choose exactly one action from the provided candidate_actions. "
    "Return JSON only in the format {\"action\":\"...\"}."
)


def build_qwen_action_prompt(
    *,
    stage: str,
    instruction: str,
    candidate_actions: Iterable[str],
    action_guidance: Mapping[str, str],
    features: Mapping[str, float],
    history: Mapping[str, object] | None = None,
) -> str:
    payload = {
        "stage": stage,
        "instruction": instruction,
        "candidate_actions": list(candidate_actions),
        "action_guidance": {str(key): str(value) for key, value in action_guidance.items()},
        "features": {str(name): _rounded_number(value) for name, value in features.items()},
        "history": dict(history or {}),
        "output_format": {"action": "one_of_candidate_actions"},
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ": "))


def parse_qwen_action(response_text: str, action_names: Iterable[str]) -> str:
    valid_actions = tuple(str(name) for name in action_names)
    cleaned = str(response_text).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        cleaned = cleaned.strip()
    if cleaned in valid_actions:
        return cleaned
    json_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if json_match is not None:
        payload = json.loads(json_match.group(0))
        action = str(payload.get("action", "")).strip()
        if action in valid_actions:
            return action
        raise ValueError(f"response does not contain a valid action: {response_text}")
    for action_name in sorted(valid_actions, key=len, reverse=True):
        if re.search(rf"\b{re.escape(action_name)}\b", cleaned):
            return action_name
    raise ValueError(f"response does not contain a valid action: {response_text}")


def _rounded_number(value: float) -> float:
    return float(round(float(value), 6))
