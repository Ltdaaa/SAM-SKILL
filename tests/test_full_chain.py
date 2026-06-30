from __future__ import annotations

import numpy as np

from instruction_focus_sam.full_chain import FullChainInputs, run_full_chain
from instruction_focus_sam.sam_executor import MockSamExecutor
from instruction_focus_sam.visual_executor import train_visual_executor
from instruction_focus_sam.visual_executor_agent import VisualExecutorAgent


class StubTextEncoder:
    def encode(self, instruction: str) -> np.ndarray:
        return np.asarray([1.0, 0.0], dtype=np.float32)


class StubDenseExtractor:
    def extract(self, image: np.ndarray) -> np.ndarray:
        dense = np.zeros((8, 8, 2), dtype=np.float32)
        dense[..., 0] = 0.1
        dense[2:6, 2:6, 0] = 2.0
        dense[..., 1] = 0.1
        return dense


def test_run_full_chain_executes_frontend_visual_executor_and_two_round_sam() -> None:
    round1_policy = train_visual_executor(
        [
            {"stage": "round1", "features": {"max_component_area_ratio": 0.01}, "target_action": "point"},
            {"stage": "round1", "features": {"max_component_area_ratio": 0.25}, "target_action": "point_box"},
        ],
        stage="round1",
        action_names=("point", "point_box"),
        epochs=120,
        learning_rate=0.1,
    )
    round2_policy = train_visual_executor(
        [
            {"stage": "round2", "features": {"round1_high_focus_outside_ratio": 0.0}, "target_action": "keep"},
            {"stage": "round2", "features": {"round1_high_focus_outside_ratio": 0.9}, "target_action": "add_pos_point"},
        ],
        stage="round2",
        action_names=("keep", "add_pos_point"),
        epochs=120,
        learning_rate=0.1,
    )
    agent = VisualExecutorAgent(round1_policy=round1_policy, round2_policy=round2_policy)
    image = np.zeros((64, 64, 3), dtype=np.uint8)

    result = run_full_chain(
        FullChainInputs(image=image, instruction="a polyp"),
        text_encoder=StubTextEncoder(),
        dense_extractor=StubDenseExtractor(),
        visual_agent=agent,
        sam_executor=MockSamExecutor(),
    )

    assert result.focus_map.shape == (8, 8)
    assert result.round1_action in {"point", "point_box"}
    assert result.round2_action in {"keep", "add_pos_point"}
    assert result.final_mask.shape == (64, 64)
    assert result.final_mask.dtype == np.bool_


def test_run_full_chain_executes_round2_positive_correction() -> None:
    round1_policy = train_visual_executor(
        [
            {"stage": "round1", "features": {"max_component_area_ratio": 0.01}, "target_action": "point"},
            {"stage": "round1", "features": {"max_component_area_ratio": 0.25}, "target_action": "point_box"},
        ],
        stage="round1",
        action_names=("point", "point_box"),
        epochs=120,
        learning_rate=0.1,
    )
    round2_policy = train_visual_executor(
        [
            {"stage": "round2", "features": {"qwen_intent_add_foreground_evidence": 0.0}, "target_action": "keep"},
            {"stage": "round2", "features": {"qwen_intent_add_foreground_evidence": 1.0}, "target_action": "add_pos_point"},
        ],
        stage="round2",
        action_names=("keep", "add_pos_point"),
        epochs=120,
        learning_rate=0.1,
    )
    agent = VisualExecutorAgent(round1_policy=round1_policy, round2_policy=round2_policy)
    image = np.zeros((64, 64, 3), dtype=np.uint8)

    class Intent:
        intent = "add_foreground_evidence"
        confidence = 1.0

    result = run_full_chain(
        FullChainInputs(image=image, instruction="a polyp"),
        text_encoder=StubTextEncoder(),
        dense_extractor=StubDenseExtractor(),
        visual_agent=agent,
        sam_executor=MockSamExecutor(),
        qwen_intent=Intent(),
    )

    assert result.round2_action == "add_pos_point"
    assert result.final_mask.shape == (64, 64)
