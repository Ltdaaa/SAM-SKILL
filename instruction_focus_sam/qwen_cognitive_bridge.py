from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Mapping


@dataclass(frozen=True)
class SemanticEnhancement:
    domain: str
    enhanced_instruction: str
    rationale: str


@dataclass(frozen=True)
class CorrectionIntent:
    defect_type: str
    intent: str
    confidence: float
    rationale: str


def build_domain_enhancement_prompt(*, instruction: str, dataset_name: str, target_class: str = "") -> str:
    payload = {
        "task": "domain_semantic_enhancement",
        "instruction": instruction,
        "dataset_name": dataset_name,
        "target_class": target_class,
        "output_format": {
            "domain": "medical_endoscopy|medical_dermoscopy|natural_image|unknown",
            "enhanced_instruction": "domain-aware text used before CLIP encoding",
            "rationale": "short reason",
        },
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ": "))


def build_defect_diagnosis_prompt(
    *,
    instruction: str,
    round1_action: str,
    state_features: Mapping[str, float],
) -> str:
    payload = {
        "task": "mask_defect_diagnosis",
        "instruction": instruction,
        "round1_action": round1_action,
        "state_features": {str(key): float(value) for key, value in state_features.items()},
        "allowed_defect_types": ["under_segmented", "over_segmented", "mixed_error", "already_good"],
        "allowed_intents": ["add_foreground_evidence", "suppress_overflow", "refine_extent", "keep_current_mask"],
        "output_format": {
            "defect_type": "one_allowed_defect_type",
            "intent": "one_allowed_intent",
            "confidence": "0_to_1",
            "rationale": "short reason",
        },
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ": "))


def parse_semantic_enhancement(response_text: str, fallback_instruction: str) -> SemanticEnhancement:
    payload = _parse_json_payload(response_text)
    return SemanticEnhancement(
        domain=str(payload.get("domain", "unknown")),
        enhanced_instruction=str(payload.get("enhanced_instruction", fallback_instruction)) or fallback_instruction,
        rationale=str(payload.get("rationale", "")),
    )


def parse_correction_intent(response_text: str) -> CorrectionIntent:
    payload = _parse_json_payload(response_text)
    return CorrectionIntent(
        defect_type=str(payload.get("defect_type", "already_good")),
        intent=str(payload.get("intent", "keep_current_mask")),
        confidence=float(payload.get("confidence", 0.0)),
        rationale=str(payload.get("rationale", "")),
    )


def correction_intent_features(intent: CorrectionIntent) -> dict[str, float]:
    names = ("add_foreground_evidence", "suppress_overflow", "refine_extent", "keep_current_mask")
    features = {f"qwen_intent_{name}": 1.0 if intent.intent == name else 0.0 for name in names}
    features["qwen_intent_confidence"] = float(max(0.0, min(1.0, intent.confidence)))
    return features


def _parse_json_payload(response_text: str) -> dict[str, object]:
    text = str(response_text).strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end >= start:
        text = text[start : end + 1]
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("Qwen cognitive response must be a JSON object")
    return payload
