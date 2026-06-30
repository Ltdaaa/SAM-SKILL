from __future__ import annotations

from collections import deque
from typing import Dict, List, Tuple

import numpy as np


Coord = Tuple[int, int]


def build_focus_map(dense_features: np.ndarray, text_embedding: np.ndarray) -> np.ndarray:
    """Build a normalized instruction focus map from dense image features."""
    dense = np.asarray(dense_features, dtype=np.float32)
    text = np.asarray(text_embedding, dtype=np.float32)
    if dense.ndim != 3:
        raise ValueError("dense_features must have shape (height, width, channels)")
    if text.ndim != 1 or text.shape[0] != dense.shape[-1]:
        raise ValueError("text_embedding must be a vector matching dense feature channels")

    dense_norm = np.linalg.norm(dense, axis=-1, keepdims=True)
    dense_unit = np.divide(dense, dense_norm, out=np.zeros_like(dense), where=dense_norm > 1e-8)
    text_norm = float(np.linalg.norm(text))
    text_unit = text / text_norm if text_norm > 1e-8 else np.zeros_like(text)

    response = np.tensordot(dense_unit, text_unit, axes=([-1], [0])).astype(np.float32)
    return normalize_response(response)


def normalize_response(response: np.ndarray) -> np.ndarray:
    arr = np.asarray(response, dtype=np.float32)
    low = float(np.min(arr))
    high = float(np.max(arr))
    if high - low <= 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - low) / (high - low)).astype(np.float32)


def focus_statistics(response: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    arr = normalize_response(response)
    height, width = arr.shape[:2]
    peak_y, peak_x = np.unravel_index(int(np.argmax(arr)), arr.shape)
    components = connected_components(arr >= float(threshold))
    largest = max(components, key=len) if components else []
    bbox = component_bbox(largest)
    bbox_aspect = 0.0
    if bbox is not None:
        y1, x1, y2, x2 = bbox
        bbox_w = max(1.0, float(x2 - x1 + 1))
        bbox_h = max(1.0, float(y2 - y1 + 1))
        bbox_aspect = bbox_w / bbox_h
    center_y = (height - 1) / 2.0
    center_x = (width - 1) / 2.0
    max_distance = max(float(np.hypot(center_y, center_x)), 1.0)
    peak_center_distance = float(np.hypot(peak_y - center_y, peak_x - center_x) / max_distance)
    edge_peak = 1.0 if peak_y in {0, height - 1} or peak_x in {0, width - 1} else 0.0
    entropy = response_entropy(arr)

    return {
        "peak_value": float(arr[peak_y, peak_x]),
        "mean_value": float(np.mean(arr)),
        "entropy": float(entropy),
        "component_count": float(len(components)),
        "max_component_area_ratio": float(len(largest) / max(height * width, 1)),
        "bbox_aspect_ratio": float(bbox_aspect),
        "peak_center_distance": float(peak_center_distance),
        "edge_peak": float(edge_peak),
    }


def response_entropy(response: np.ndarray) -> float:
    arr = np.asarray(response, dtype=np.float32)
    total = float(np.sum(arr))
    if total <= 1e-8:
        return 0.0
    probs = (arr / total).reshape(-1)
    probs = probs[probs > 1e-8]
    return float(-np.sum(probs * np.log(probs)))


def largest_component(response: np.ndarray, threshold: float = 0.5) -> List[Coord]:
    components = connected_components(np.asarray(response) >= float(threshold))
    return max(components, key=len) if components else []


def connected_components(mask: np.ndarray) -> List[List[Coord]]:
    arr = np.asarray(mask, dtype=bool)
    height, width = arr.shape[:2]
    visited = np.zeros((height, width), dtype=bool)
    components: List[List[Coord]] = []
    for y in range(height):
        for x in range(width):
            if visited[y, x] or not arr[y, x]:
                continue
            component: List[Coord] = []
            queue: deque[Coord] = deque([(y, x)])
            visited[y, x] = True
            while queue:
                cy, cx = queue.popleft()
                component.append((cy, cx))
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if ny < 0 or ny >= height or nx < 0 or nx >= width:
                        continue
                    if visited[ny, nx] or not arr[ny, nx]:
                        continue
                    visited[ny, nx] = True
                    queue.append((ny, nx))
            components.append(component)
    return components


def component_bbox(component: List[Coord]) -> Tuple[int, int, int, int] | None:
    if not component:
        return None
    ys = [item[0] for item in component]
    xs = [item[1] for item in component]
    return min(ys), min(xs), max(ys), max(xs)
