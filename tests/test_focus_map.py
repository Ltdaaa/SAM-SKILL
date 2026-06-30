from __future__ import annotations

import numpy as np

from instruction_focus_sam.focus import build_focus_map, focus_statistics


def test_build_focus_map_peaks_at_text_aligned_dense_feature() -> None:
    dense = np.zeros((4, 5, 3), dtype=np.float32)
    dense[1, 3] = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    dense[2, 1] = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
    text = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)

    response = build_focus_map(dense, text)

    assert response.shape == (4, 5)
    assert np.unravel_index(int(np.argmax(response)), response.shape) == (1, 3)
    assert float(response.min()) >= 0.0
    assert float(response.max()) <= 1.0


def test_focus_statistics_describe_peak_and_largest_component() -> None:
    response = np.zeros((8, 8), dtype=np.float32)
    response[2:5, 3:6] = 1.0
    response[6, 0] = 0.9

    stats = focus_statistics(response, threshold=0.5)

    assert stats["peak_value"] == 1.0
    assert stats["component_count"] == 2.0
    assert stats["max_component_area_ratio"] == 9.0 / 64.0
    assert 0.95 <= stats["bbox_aspect_ratio"] <= 1.05
    assert stats["edge_peak"] == 0.0
