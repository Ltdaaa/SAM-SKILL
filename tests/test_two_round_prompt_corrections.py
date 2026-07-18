from __future__ import annotations

import numpy as np

from instruction_focus_sam.prompt_skills import Prompt
from instruction_focus_sam.two_round_trajectory import build_round2_correction_specs


def test_prompt_can_store_negative_points() -> None:
    prompt = Prompt(kind="point", point=(10.0, 10.0), negative_points=((20.0, 20.0),))
    assert prompt.negative_points == ((20.0, 20.0),)


def test_build_round2_correction_specs_emits_negative_point_for_extra_region() -> None:
    extra_mask = np.zeros((32, 32), dtype=bool)
    extra_mask[8:16, 8:16] = True
    specs = build_round2_correction_specs(
        feedback_type="over_segmented",
        missing_mask=np.zeros((32, 32), dtype=bool),
        extra_mask=extra_mask,
        image_shape=(32, 32),
    )
    assert any(spec.action_type == "add_neg_point" for spec in specs)


def test_build_round2_correction_specs_emits_combined_points_for_mixed_error() -> None:
    missing = np.zeros((8, 8), dtype=bool)
    missing[0:2, 0:2] = True
    missing[6:8, 6:8] = True
    extra = np.zeros((8, 8), dtype=bool)
    extra[0:2, 6:8] = True
    extra[6:8, 0:2] = True

    specs = build_round2_correction_specs(
        feedback_type="mixed_error",
        missing_mask=missing,
        extra_mask=extra,
        image_shape=(8, 8),
    )

    combined = next(spec for spec in specs if spec.action_type == "add_pos_neg_points")
    assert combined.prompt.points is not None
    assert len(combined.prompt.points) == 2
    assert combined.prompt.negative_points is not None
    assert len(combined.prompt.negative_points) == 2
