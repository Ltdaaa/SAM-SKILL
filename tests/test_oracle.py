from __future__ import annotations

import numpy as np
import pytest

from instruction_focus_sam.oracle import mask_iou


def test_mask_iou_computes_without_full_frame_logical_temporaries(monkeypatch: pytest.MonkeyPatch) -> None:
    predicted = np.zeros((8, 8), dtype=bool)
    target = np.zeros((8, 8), dtype=bool)
    predicted[1:5, 2:6] = True
    target[2:6, 3:7] = True

    def _unexpected(*args, **kwargs):
        raise AssertionError("full-frame logical temporary should not be used")

    monkeypatch.setattr(np, "logical_or", _unexpected)
    monkeypatch.setattr(np, "logical_and", _unexpected)

    score = mask_iou(predicted, target)

    assert score == pytest.approx(9.0 / 23.0)
