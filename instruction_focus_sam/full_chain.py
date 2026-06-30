from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .focus import build_focus_map, focus_statistics
from .qwen_cognitive_bridge import correction_intent_features
from .sam_executor import SamExecutor
from .two_round_agent_features import build_round2_correction_prompt_from_state, build_round2_state_features
from .two_round_trajectory import merge_prompts
from .visual_executor_agent import VisualExecutorAgent
from .prompt_skills import build_prompt


class TextEncoder(Protocol):
    def encode(self, instruction: str) -> np.ndarray:
        ...


class DenseFeatureExtractor(Protocol):
    def extract(self, image: np.ndarray) -> np.ndarray:
        ...


@dataclass(frozen=True)
class FullChainInputs:
    image: np.ndarray
    instruction: str


@dataclass(frozen=True)
class FullChainResult:
    focus_map: np.ndarray
    round1_action: str
    round2_action: str
    round1_mask: np.ndarray
    final_mask: np.ndarray
    round1_features: dict[str, float]
    round2_features: dict[str, float]


def run_full_chain(
    inputs: FullChainInputs,
    *,
    text_encoder: TextEncoder,
    dense_extractor: DenseFeatureExtractor,
    visual_agent: VisualExecutorAgent,
    sam_executor: SamExecutor,
    qwen_intent=None,
) -> FullChainResult:
    image = np.asarray(inputs.image)
    dense = dense_extractor.extract(image)
    text_embedding = text_encoder.encode(inputs.instruction)
    if text_embedding.shape[-1] != dense.shape[-1]:
        text_embedding = _project_like_dense(text_embedding, dense.shape[-1])
    focus_map = build_focus_map(dense, text_embedding)

    round1_features = dict(focus_statistics(focus_map))
    round1_action = visual_agent.select_round1(round1_features, instruction=inputs.instruction)
    round1_prompt = build_prompt(round1_action, focus_map, image.shape[:2])
    round1_result = sam_executor.segment(image, round1_prompt)

    round2_features = build_round2_state_features(focus_map=focus_map, round1_mask=round1_result.mask)
    if qwen_intent is not None:
        round2_features.update(correction_intent_features(qwen_intent))
    round2_action = visual_agent.select_round2(round2_features, instruction=inputs.instruction)
    if round2_action == "keep":
        final_mask = round1_result.mask
    else:
        correction_prompt = build_round2_correction_prompt_from_state(
            action=round2_action,
            focus_map=focus_map,
            round1_mask=round1_result.mask,
            image_shape=image.shape[:2],
            base_prompt=round1_prompt,
        )
        merged = merge_prompts(round1_prompt, correction_prompt)
        final_mask = sam_executor.segment(image, merged).mask

    return FullChainResult(
        focus_map=focus_map,
        round1_action=round1_action,
        round2_action=round2_action,
        round1_mask=round1_result.mask,
        final_mask=final_mask,
        round1_features=round1_features,
        round2_features=round2_features,
    )


def _project_like_dense(vector: np.ndarray, output_dim: int) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    if arr.size == output_dim:
        return arr
    if arr.size > output_dim:
        return arr[:output_dim]
    padded = np.zeros((output_dim,), dtype=np.float32)
    padded[: arr.size] = arr
    return padded
