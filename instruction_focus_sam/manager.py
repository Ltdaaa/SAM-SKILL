from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Mapping

import numpy as np

from .manager_features import default_mixed_manager_feature_names


Action = str
ACTION_NAMES = ("point", "box", "point_box")
DEFAULT_MANAGER_FEATURE_NAMES = default_mixed_manager_feature_names()


@dataclass(frozen=True)
class RuleBasedManager:
    point_area_cutoff: float = 0.03
    box_area_cutoff: float = 0.30
    fragmented_component_cutoff: float = 3.0

    def select(self, features: Mapping[str, float], instruction: str | None = None) -> Action:
        area = float(features.get("max_component_area_ratio", 0.0))
        components = float(features.get("component_count", 0.0))
        aspect = float(features.get("bbox_aspect_ratio", 1.0))
        if area <= self.point_area_cutoff:
            return "point"
        if area >= self.box_area_cutoff:
            return "box"
        if components >= self.fragmented_component_cutoff or aspect >= 2.5 or aspect <= 0.4:
            return "point_box"
        return "point_box"


class CentroidManager:
    """Small trainable baseline that routes by nearest class centroid."""

    def __init__(self, feature_names: Iterable[str]) -> None:
        self.feature_names = tuple(feature_names)
        self.centroids: Dict[str, np.ndarray] = {}
        self.feature_means = np.zeros((len(self.feature_names),), dtype=np.float32)
        self.feature_scales = np.ones((len(self.feature_names),), dtype=np.float32)

    def fit(self, rows: Iterable[Mapping[str, float]], labels: Iterable[str]) -> "CentroidManager":
        buckets: Dict[str, list[np.ndarray]] = {name: [] for name in ACTION_NAMES}
        all_vectors: list[np.ndarray] = []
        for row, label in zip(rows, labels):
            if label not in buckets:
                raise ValueError(f"unknown action label: {label}")
            vector = self._vector(row)
            buckets[label].append(vector)
            all_vectors.append(vector)
        if not all_vectors:
            raise ValueError("cannot fit manager without training rows")
        stacked = np.stack(all_vectors, axis=0)
        self.feature_means = np.mean(stacked, axis=0).astype(np.float32)
        self.feature_scales = np.std(stacked, axis=0).astype(np.float32)
        self.feature_scales = np.where(self.feature_scales > 1e-6, self.feature_scales, 1.0).astype(np.float32)
        self.centroids = {
            label: np.mean(np.stack([self._normalize_vector(item) for item in items], axis=0), axis=0).astype(np.float32)
            for label, items in buckets.items()
            if items
        }
        if not self.centroids:
            raise ValueError("cannot fit manager without training rows")
        return self

    def to_payload(self) -> dict[str, object]:
        if not self.centroids:
            raise ValueError("manager must be fit before serialization")
        return {
            "feature_names": list(self.feature_names),
            "feature_means": self.feature_means.astype(np.float32).tolist(),
            "feature_scales": self.feature_scales.astype(np.float32).tolist(),
            "centroids": {
                label: self.centroids[label].astype(np.float32).tolist()
                for label in sorted(self.centroids)
            },
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> "CentroidManager":
        feature_names = tuple(str(name) for name in payload.get("feature_names", ()))
        if not feature_names:
            raise ValueError("payload must include feature_names")
        centroids_payload = payload.get("centroids")
        if not isinstance(centroids_payload, Mapping):
            raise ValueError("payload must include centroids")
        manager = cls(feature_names)
        feature_means = payload.get("feature_means")
        feature_scales = payload.get("feature_scales")
        if feature_means is not None:
            manager.feature_means = np.asarray(feature_means, dtype=np.float32)
        if feature_scales is not None:
            manager.feature_scales = np.asarray(feature_scales, dtype=np.float32)
            manager.feature_scales = np.where(manager.feature_scales > 1e-6, manager.feature_scales, 1.0).astype(np.float32)
        manager.centroids = {
            str(label): np.asarray(vector, dtype=np.float32)
            for label, vector in centroids_payload.items()
        }
        if not manager.centroids:
            raise ValueError("payload must include at least one centroid")
        return manager

    def select(self, features: Mapping[str, float], instruction: str | None = None) -> Action:
        if not self.centroids:
            raise ValueError("manager must be fit before select")
        vector = self._normalize_vector(self._vector(features))
        return min(self.centroids, key=lambda label: float(np.sum((vector - self.centroids[label]) ** 2)))

    def _vector(self, row: Mapping[str, float]) -> np.ndarray:
        return np.asarray([float(row.get(name, 0.0)) for name in self.feature_names], dtype=np.float32)

    def _normalize_vector(self, vector: np.ndarray) -> np.ndarray:
        return ((np.asarray(vector, dtype=np.float32) - self.feature_means) / self.feature_scales).astype(np.float32)


def save_centroid_manager_json(path: Path, manager: CentroidManager) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manager.to_payload(), indent=2, ensure_ascii=False), encoding="utf-8")


def load_centroid_manager_json(path: Path) -> CentroidManager:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return CentroidManager.from_payload(payload)
