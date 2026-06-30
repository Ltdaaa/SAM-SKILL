from __future__ import annotations

from pathlib import Path

import numpy as np

from instruction_focus_sam.visual_executor import (
    VisualExecutorPolicy,
    build_visual_executor_examples_from_sft,
    evaluate_visual_executor,
    train_visual_executor,
)


def _write_jsonl(path: Path, rows: list[str]) -> None:
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_train_visual_executor_learns_separable_round1_actions() -> None:
    examples = [
        {"stage": "round1", "features": {"area": 0.01, "components": 1.0}, "target_action": "point"},
        {"stage": "round1", "features": {"area": 0.02, "components": 1.0}, "target_action": "point"},
        {"stage": "round1", "features": {"area": 0.85, "components": 1.0}, "target_action": "box"},
        {"stage": "round1", "features": {"area": 0.90, "components": 1.0}, "target_action": "box"},
    ]

    policy = train_visual_executor(
        examples,
        stage="round1",
        action_names=("point", "box"),
        epochs=250,
        learning_rate=0.2,
        seed=7,
    )

    assert policy.predict({"area": 0.01, "components": 1.0}) == "point"
    assert policy.predict({"area": 0.95, "components": 1.0}) == "box"


def test_visual_executor_payload_round_trip_preserves_prediction() -> None:
    examples = [
        {"stage": "round2", "features": {"missing": 0.7, "extra": 0.0}, "target_action": "add_pos_point"},
        {"stage": "round2", "features": {"missing": 0.0, "extra": 0.8}, "target_action": "add_neg_point"},
    ]
    policy = train_visual_executor(
        examples,
        stage="round2",
        action_names=("add_pos_point", "add_neg_point"),
        epochs=150,
        learning_rate=0.2,
        seed=3,
    )

    restored = VisualExecutorPolicy.from_payload(policy.to_payload())

    assert restored.predict({"missing": 0.9, "extra": 0.0}) == "add_pos_point"
    assert restored.predict({"missing": 0.0, "extra": 0.9}) == "add_neg_point"


def test_build_visual_executor_examples_from_sft_reads_cached_features(tmp_path: Path) -> None:
    train_path = tmp_path / "train.jsonl"
    _write_jsonl(
        train_path,
        [
            '{"stage":"round1","features":{"peak":1.0,"area":0.2},"target_action":"point_box"}',
            '{"stage":"round2","features":{"missing":0.4,"extra":0.0},"target_action":"add_pos_point"}',
        ],
    )

    examples = build_visual_executor_examples_from_sft(train_path)

    assert len(examples) == 2
    assert examples[0]["stage"] == "round1"
    assert examples[1]["target_action"] == "add_pos_point"


def test_evaluate_visual_executor_reports_accuracy() -> None:
    examples = [
        {"stage": "round1", "features": {"x": 0.0}, "target_action": "point"},
        {"stage": "round1", "features": {"x": 1.0}, "target_action": "box"},
    ]
    policy = VisualExecutorPolicy(
        stage="round1",
        action_names=("point", "box"),
        feature_names=("x",),
        feature_mean=np.asarray([0.0], dtype=np.float32),
        feature_scale=np.asarray([1.0], dtype=np.float32),
        weights=np.asarray([[-1.0, 1.0]], dtype=np.float32),
        bias=np.asarray([0.5, -0.75], dtype=np.float32),
    )

    metrics = evaluate_visual_executor(policy, examples)

    assert metrics["sample_count"] == 2
    assert metrics["accuracy"] == 1.0
