from __future__ import annotations

import numpy as np

from instruction_focus_sam.prompt_skills import Prompt
from instruction_focus_sam.two_round_agent_features import (
    build_round2_correction_prompt_from_state,
    build_round2_state_features,
)


def test_build_round2_state_features_uses_focus_mask_consistency_only() -> None:
    focus_map = np.asarray(
        [
            [0.1, 0.2, 0.9, 0.9],
            [0.1, 0.2, 0.8, 0.8],
            [0.1, 0.1, 0.2, 0.2],
            [0.1, 0.1, 0.2, 0.2],
        ],
        dtype=np.float32,
    )
    round1_mask = np.zeros((8, 8), dtype=bool)
    round1_mask[4:8, 0:4] = True

    features = build_round2_state_features(focus_map=focus_map, round1_mask=round1_mask)

    assert 0.0 <= features["round1_mask_area_ratio"] <= 1.0
    assert features["round1_focus_peak_inside"] == 0.0
    assert features["round1_high_focus_outside_ratio"] > 0.5


def test_build_round2_correction_prompt_from_state_generates_negative_point() -> None:
    focus_map = np.zeros((4, 4), dtype=np.float32)
    focus_map[0:2, 0:2] = 0.9
    round1_mask = np.zeros((8, 8), dtype=bool)
    round1_mask[4:8, 4:8] = True
    base_prompt = Prompt(kind="point", point=(6.0, 6.0))

    correction = build_round2_correction_prompt_from_state(
        action="add_neg_point",
        focus_map=focus_map,
        round1_mask=round1_mask,
        image_shape=(8, 8),
        base_prompt=base_prompt,
    )

    assert correction.kind == "point"
    assert correction.negative_points is not None
    assert len(correction.negative_points) == 1


def test_build_round2_correction_prompt_supports_multi_positive_points() -> None:
    focus_map = np.zeros((8, 8), dtype=np.float32)
    focus_map[0:2, 0:2] = 1.0
    focus_map[6:8, 6:8] = 1.0
    round1_mask = np.zeros((8, 8), dtype=bool)

    correction = build_round2_correction_prompt_from_state(
        action="add_pos_points", focus_map=focus_map, round1_mask=round1_mask,
        image_shape=(8, 8), base_prompt=Prompt(kind="point", point=(4.0, 4.0)),
    )

    assert correction.points is not None
    assert len(correction.points) == 2
    assert correction.negative_points is None


def test_build_round2_correction_prompt_supports_multi_negative_points() -> None:
    focus_map = np.ones((8, 8), dtype=np.float32)
    focus_map[0:2, 0:2] = 0.0
    focus_map[6:8, 6:8] = 0.0
    round1_mask = np.zeros((8, 8), dtype=bool)
    round1_mask[0:2, 0:2] = True
    round1_mask[6:8, 6:8] = True

    correction = build_round2_correction_prompt_from_state(
        action="add_neg_points", focus_map=focus_map, round1_mask=round1_mask,
        image_shape=(8, 8), base_prompt=Prompt(kind="point", point=(4.0, 4.0)),
    )

    assert correction.negative_points is not None
    assert len(correction.negative_points) == 2
    assert correction.points is None


def test_build_round2_correction_prompt_supports_combined_points() -> None:
    focus_map = np.zeros((8, 8), dtype=np.float32)
    focus_map[0:2, 0:2] = 1.0
    focus_map[6:8, 6:8] = 1.0
    round1_mask = np.zeros((8, 8), dtype=bool)
    round1_mask[0:2, 6:8] = True
    round1_mask[6:8, 0:2] = True

    correction = build_round2_correction_prompt_from_state(
        action="add_pos_neg_points", focus_map=focus_map, round1_mask=round1_mask,
        image_shape=(8, 8), base_prompt=Prompt(kind="point", point=(4.0, 4.0)),
    )

    assert correction.points is not None
    assert len(correction.points) == 2
    assert correction.negative_points is not None
    assert len(correction.negative_points) == 2
