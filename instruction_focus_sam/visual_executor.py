from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np


ROUND1_VISUAL_ACTIONS = ("point", "box", "point_box")
ROUND2_VISUAL_ACTIONS = (
    "keep", "add_pos_point", "add_neg_point", "add_pos_points",
    "add_neg_points", "add_pos_neg_points", "refine_box",
)


@dataclass(frozen=True)
class VisualExecutorPolicy:
    """Lightweight trainable skill executor backed by a numpy softmax head."""

    stage: str
    action_names: tuple[str, ...]
    feature_names: tuple[str, ...]
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    weights: np.ndarray
    bias: np.ndarray

    def predict(self, features: Mapping[str, float]) -> str:
        probabilities = self.predict_proba(features)
        scores = [float(probabilities[action]) for action in self.action_names]
        return self.action_names[int(np.argmax(scores))]

    def predict_proba(self, features: Mapping[str, float]) -> dict[str, float]:
        vector = _vectorize_features(features, self.feature_names)
        normalized = (vector - self.feature_mean) / self.feature_scale
        logits = normalized @ self.weights + self.bias
        probabilities = _softmax(logits)
        return {action: float(probabilities[index]) for index, action in enumerate(self.action_names)}

    def to_payload(self) -> dict[str, object]:
        return {
            "stage": self.stage,
            "action_names": list(self.action_names),
            "feature_names": list(self.feature_names),
            "feature_mean": self.feature_mean.astype(np.float32).tolist(),
            "feature_scale": self.feature_scale.astype(np.float32).tolist(),
            "weights": self.weights.astype(np.float32).tolist(),
            "bias": self.bias.astype(np.float32).tolist(),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> "VisualExecutorPolicy":
        return cls(
            stage=str(payload["stage"]),
            action_names=tuple(str(item) for item in payload["action_names"]),  # type: ignore[index]
            feature_names=tuple(str(item) for item in payload["feature_names"]),  # type: ignore[index]
            feature_mean=np.asarray(payload["feature_mean"], dtype=np.float32),
            feature_scale=np.asarray(payload["feature_scale"], dtype=np.float32),
            weights=np.asarray(payload["weights"], dtype=np.float32),
            bias=np.asarray(payload["bias"], dtype=np.float32),
        )


def build_visual_executor_examples_from_sft(path: Path) -> list[dict[str, object]]:
    examples: list[dict[str, object]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            features = row.get("features", {})
            if not isinstance(features, dict):
                continue
            examples.append(
                {
                    "stage": str(row.get("stage", "")),
                    "features": {str(key): float(value) for key, value in features.items()},
                    "target_action": str(row.get("target_action", "")),
                    "dataset_name": str(row.get("dataset_name", "")),
                    "image_id": str(row.get("image_id", "")),
                }
            )
    return examples


def train_visual_executor(
    examples: Iterable[Mapping[str, object]],
    *,
    stage: str,
    action_names: Sequence[str] | None = None,
    epochs: int = 300,
    learning_rate: float = 0.05,
    l2: float = 1e-4,
    seed: int = 42,
) -> VisualExecutorPolicy:
    filtered = [example for example in examples if str(example.get("stage", "")) == stage]
    if not filtered:
        raise ValueError(f"no examples found for stage: {stage}")
    actions = tuple(action_names or _default_actions_for_stage(stage))
    feature_names = _collect_feature_names(filtered)
    x_raw = np.stack([_vectorize_features(_features(example), feature_names) for example in filtered], axis=0)
    y = np.asarray([_action_index(str(example.get("target_action", "")), actions) for example in filtered], dtype=np.int64)
    feature_mean = np.mean(x_raw, axis=0).astype(np.float32)
    feature_scale = np.std(x_raw, axis=0).astype(np.float32)
    feature_scale = np.where(feature_scale > 1e-6, feature_scale, 1.0).astype(np.float32)
    x = ((x_raw - feature_mean) / feature_scale).astype(np.float32)

    rng = np.random.default_rng(int(seed))
    weights = rng.normal(0.0, 0.01, size=(x.shape[1], len(actions))).astype(np.float32)
    bias = np.zeros((len(actions),), dtype=np.float32)
    one_hot = np.eye(len(actions), dtype=np.float32)[y]
    sample_count = max(int(x.shape[0]), 1)

    for _ in range(max(int(epochs), 1)):
        logits = x @ weights + bias
        probabilities = _softmax(logits)
        error = (probabilities - one_hot) / float(sample_count)
        grad_w = x.T @ error + float(l2) * weights
        grad_b = np.sum(error, axis=0)
        weights = (weights - float(learning_rate) * grad_w).astype(np.float32)
        bias = (bias - float(learning_rate) * grad_b).astype(np.float32)

    return VisualExecutorPolicy(
        stage=stage,
        action_names=actions,
        feature_names=feature_names,
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        weights=weights,
        bias=bias,
    )


def evaluate_visual_executor(policy: VisualExecutorPolicy, examples: Iterable[Mapping[str, object]]) -> dict[str, object]:
    total = 0
    correct = 0
    confusion: dict[str, dict[str, int]] = {}
    for example in examples:
        if str(example.get("stage", "")) != policy.stage:
            continue
        expected = str(example.get("target_action", ""))
        predicted = policy.predict(_features(example))
        total += 1
        correct += int(predicted == expected)
        confusion.setdefault(expected, {})
        confusion[expected][predicted] = confusion[expected].get(predicted, 0) + 1
    return {
        "stage": policy.stage,
        "sample_count": total,
        "accuracy": float(correct / max(total, 1)),
        "correct_count": correct,
        "confusion": confusion,
    }


def save_visual_executor_policy(path: Path, policy: VisualExecutorPolicy) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(policy.to_payload(), indent=2, ensure_ascii=False), encoding="utf-8")


def load_visual_executor_policy(path: Path) -> VisualExecutorPolicy:
    return VisualExecutorPolicy.from_payload(json.loads(Path(path).read_text(encoding="utf-8")))


def _default_actions_for_stage(stage: str) -> tuple[str, ...]:
    if stage == "round1":
        return ROUND1_VISUAL_ACTIONS
    if stage == "round2":
        return ROUND2_VISUAL_ACTIONS
    raise ValueError(f"unsupported visual executor stage: {stage}")


def _collect_feature_names(examples: Iterable[Mapping[str, object]]) -> tuple[str, ...]:
    names: set[str] = set()
    for example in examples:
        names.update(_features(example))
    if not names:
        raise ValueError("visual executor examples must include numeric features")
    return tuple(sorted(names))


def _features(example: Mapping[str, object]) -> dict[str, float]:
    value = example.get("features", {})
    if not isinstance(value, Mapping):
        return {}
    return {str(key): float(item) for key, item in value.items()}


def _vectorize_features(features: Mapping[str, float], feature_names: Sequence[str]) -> np.ndarray:
    return np.asarray([float(features.get(name, 0.0)) for name in feature_names], dtype=np.float32)


def _action_index(action: str, action_names: Sequence[str]) -> int:
    if action not in action_names:
        raise ValueError(f"unknown action label for visual executor: {action}")
    return tuple(action_names).index(action)


def _softmax(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float32)
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)
