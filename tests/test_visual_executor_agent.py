from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from instruction_focus_sam.visual_executor import VisualExecutorPolicy, save_visual_executor_policy
from instruction_focus_sam.visual_executor_agent import VisualExecutorAgent


def test_visual_executor_agent_loads_policies_and_routes_actions(tmp_path: Path) -> None:
    round1 = VisualExecutorPolicy(
        stage="round1",
        action_names=("point", "box"),
        feature_names=("x",),
        feature_mean=np.asarray([0.0], dtype=np.float32),
        feature_scale=np.asarray([1.0], dtype=np.float32),
        weights=np.asarray([[-1.0, 1.0]], dtype=np.float32),
        bias=np.asarray([0.5, -0.75], dtype=np.float32),
    )
    round2 = VisualExecutorPolicy(
        stage="round2",
        action_names=("keep", "add_pos_point"),
        feature_names=("missing",),
        feature_mean=np.asarray([0.0], dtype=np.float32),
        feature_scale=np.asarray([1.0], dtype=np.float32),
        weights=np.asarray([[-1.0, 1.0]], dtype=np.float32),
        bias=np.asarray([0.5, -0.75], dtype=np.float32),
    )
    save_visual_executor_policy(tmp_path / "round1_policy.json", round1)
    save_visual_executor_policy(tmp_path / "round2_policy.json", round2)

    agent = VisualExecutorAgent.load(tmp_path)

    assert agent.select_round1({"x": 1.0}) == "box"
    assert agent.select_round2({"missing": 1.0}) == "add_pos_point"
