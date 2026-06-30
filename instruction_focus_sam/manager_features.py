from __future__ import annotations

from typing import Mapping

import numpy as np

from .focus import focus_statistics, normalize_response


BASE_MANAGER_STAT_FEATURE_NAMES = (
    "peak_value",
    "mean_value",
    "entropy",
    "component_count",
    "max_component_area_ratio",
    "bbox_aspect_ratio",
    "peak_center_distance",
    "edge_peak",
)
DEFAULT_TOPK_RATIO = 0.1
DEFAULT_POOLED_DIM = 16


def default_mixed_manager_feature_names(pooled_dim: int = DEFAULT_POOLED_DIM) -> tuple[str, ...]:
    pooled_dim = max(int(pooled_dim), 1)
    return (
        *BASE_MANAGER_STAT_FEATURE_NAMES,
        *(f"dino_local_mean_{index}" for index in range(pooled_dim)),
        *(f"dino_local_max_{index}" for index in range(pooled_dim)),
    )


def build_mixed_manager_features(
    dense_features: np.ndarray,
    focus_map: np.ndarray,
    threshold: float = 0.5,
    topk_ratio: float = DEFAULT_TOPK_RATIO,
    pooled_dim: int = DEFAULT_POOLED_DIM,
) -> dict[str, float]:
    stats = focus_statistics(focus_map, threshold=threshold)
    local_mean, local_max = _pool_local_dense_features(
        dense_features,
        focus_map,
        topk_ratio=topk_ratio,
    )
    compressed_mean = _compress_vector(local_mean, output_dim=pooled_dim)
    compressed_max = _compress_vector(local_max, output_dim=pooled_dim)
    payload: dict[str, float] = {name: float(stats.get(name, 0.0)) for name in BASE_MANAGER_STAT_FEATURE_NAMES}
    for index, value in enumerate(compressed_mean):
        payload[f"dino_local_mean_{index}"] = float(value)
    for index, value in enumerate(compressed_max):
        payload[f"dino_local_max_{index}"] = float(value)
    return payload


def _pool_local_dense_features(
    dense_features: np.ndarray,
    focus_map: np.ndarray,
    topk_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    dense = np.asarray(dense_features, dtype=np.float32)
    if dense.ndim != 3:
        raise ValueError("dense_features must have shape (height, width, channels)")
    focus = normalize_response(np.asarray(focus_map, dtype=np.float32))
    if focus.shape != dense.shape[:2]:
        raise ValueError("focus_map must match dense feature spatial shape")

    flat_focus = focus.reshape(-1)
    flat_dense = dense.reshape(-1, dense.shape[-1])
    count = max(1, int(np.ceil(float(np.clip(topk_ratio, 0.0, 1.0)) * flat_focus.shape[0])))
    count = min(count, flat_focus.shape[0])
    selected_indices = np.argpartition(flat_focus, -count)[-count:]
    selected = flat_dense[selected_indices]
    normalized = _normalize_rows(selected)
    local_mean = np.mean(normalized, axis=0) if normalized.size else np.zeros((dense.shape[-1],), dtype=np.float32)
    local_max = np.max(normalized, axis=0) if normalized.size else np.zeros((dense.shape[-1],), dtype=np.float32)
    return local_mean.astype(np.float32), local_max.astype(np.float32)


def _compress_vector(vector: np.ndarray, output_dim: int) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    output_dim = max(int(output_dim), 1)
    if arr.size == 0:
        return np.zeros((output_dim,), dtype=np.float32)
    chunks = np.array_split(arr, output_dim)
    return np.asarray([float(np.mean(chunk)) if chunk.size else 0.0 for chunk in chunks], dtype=np.float32)


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return np.divide(arr, norms, out=np.zeros_like(arr), where=norms > 1e-8)
