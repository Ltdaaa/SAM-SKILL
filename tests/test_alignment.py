from __future__ import annotations

import numpy as np
import pytest

from instruction_focus_sam.alignment import LinearTextProjector


def test_linear_text_projector_truncates_to_target_dim_by_default() -> None:
    projector = LinearTextProjector(input_dim=4, output_dim=2)

    projected = projector.project(np.asarray([3.0, 4.0, 9.0, 10.0], dtype=np.float32))

    assert projected.shape == (2,)
    assert np.linalg.norm(projected) == pytest.approx(1.0)
    assert projected.tolist() == pytest.approx([0.6, 0.8])


def test_linear_text_projector_pads_when_target_dim_is_larger() -> None:
    projector = LinearTextProjector(input_dim=2, output_dim=4)

    projected = projector.project(np.asarray([0.0, 2.0], dtype=np.float32))

    assert projected.shape == (4,)
    assert projected.tolist() == pytest.approx([0.0, 1.0, 0.0, 0.0])


def test_linear_text_projector_accepts_learned_weight_and_bias() -> None:
    projector = LinearTextProjector(
        input_dim=3,
        output_dim=2,
        weight=np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0]], dtype=np.float32),
        bias=np.asarray([0.0, 1.0], dtype=np.float32),
    )

    projected = projector.project(np.asarray([2.0, 3.0, 4.0], dtype=np.float32))

    assert projected.tolist() == pytest.approx([2.0 / np.sqrt(68.0), 8.0 / np.sqrt(68.0)])
