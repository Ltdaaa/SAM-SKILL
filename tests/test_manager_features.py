from __future__ import annotations

import numpy as np

from instruction_focus_sam.manager_features import build_mixed_manager_features, default_mixed_manager_feature_names


def test_build_mixed_manager_features_includes_stats_and_pooled_features() -> None:
    dense = np.zeros((2, 2, 4), dtype=np.float32)
    dense[0, 0] = np.asarray([2.0, 0.0, 0.0, 0.0], dtype=np.float32)
    dense[1, 1] = np.asarray([0.0, 3.0, 0.0, 0.0], dtype=np.float32)
    focus_map = np.asarray([[1.0, 0.1], [0.2, 0.3]], dtype=np.float32)

    features = build_mixed_manager_features(dense, focus_map, pooled_dim=2, topk_ratio=0.25)

    assert "mean_value" in features
    assert "dino_local_mean_0" in features
    assert "dino_local_mean_1" in features
    assert "dino_local_max_0" in features
    assert "dino_local_max_1" in features


def test_default_mixed_manager_feature_names_matches_feature_output_size() -> None:
    dense = np.ones((2, 2, 4), dtype=np.float32)
    focus_map = np.asarray([[0.9, 0.1], [0.2, 0.3]], dtype=np.float32)

    features = build_mixed_manager_features(dense, focus_map, pooled_dim=2, topk_ratio=0.5)
    names = default_mixed_manager_feature_names(pooled_dim=2)

    assert tuple(features.keys()) == names
