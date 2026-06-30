from __future__ import annotations

from pathlib import Path

import numpy as np

from instruction_focus_sam.focus import focus_statistics
from instruction_focus_sam.manager import (
    CentroidManager,
    RuleBasedManager,
    load_centroid_manager_json,
    save_centroid_manager_json,
)
from instruction_focus_sam.oracle import best_oracle_action
from instruction_focus_sam.pipeline import InstructionFocusSamPipeline
from instruction_focus_sam.sam_executor import MockSamExecutor


def test_rule_based_manager_routes_compact_focus_to_point() -> None:
    response = np.zeros((10, 10), dtype=np.float32)
    response[5, 5] = 1.0
    stats = focus_statistics(response, threshold=0.5)

    action = RuleBasedManager().select(stats)

    assert action == "point"


def test_rule_based_manager_routes_large_focus_to_box() -> None:
    response = np.zeros((10, 10), dtype=np.float32)
    response[2:8, 1:9] = 1.0
    stats = focus_statistics(response, threshold=0.5)

    action = RuleBasedManager().select(stats)

    assert action == "box"


def test_oracle_label_selects_highest_iou_action() -> None:
    label = best_oracle_action({"point": 0.42, "box": 0.58, "point_box": 0.71})

    assert label == "point_box"


def test_pipeline_returns_selected_action_prompt_and_mask() -> None:
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    response = np.zeros((8, 8), dtype=np.float32)
    response[2:5, 3:6] = 1.0

    pipeline = InstructionFocusSamPipeline(manager=RuleBasedManager(), sam_executor=MockSamExecutor())
    result = pipeline.run(image=image, focus_map=response)

    assert result.action in {"point", "box", "point_box"}
    assert result.prompt.kind == result.action
    assert result.mask.shape == (80, 80)
    assert result.mask.dtype == np.bool_


def test_pipeline_passes_dense_features_to_custom_feature_extractor() -> None:
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    response = np.zeros((8, 8), dtype=np.float32)
    response[2:5, 3:6] = 1.0
    dense = np.ones((8, 8, 4), dtype=np.float32)

    received = {}

    def feature_extractor(focus_map: np.ndarray, dense_features: np.ndarray | None, threshold: float) -> dict[str, float]:
        received["dense_shape"] = None if dense_features is None else dense_features.shape
        return {"max_component_area_ratio": 0.01, "component_count": 1.0, "bbox_aspect_ratio": 1.0}

    pipeline = InstructionFocusSamPipeline(
        manager=RuleBasedManager(),
        sam_executor=MockSamExecutor(),
        feature_extractor=feature_extractor,
    )
    result = pipeline.run(image=image, focus_map=response, dense_features=dense)

    assert received["dense_shape"] == (8, 8, 4)
    assert result.action == "point"


def test_pipeline_passes_instruction_to_text_aware_manager() -> None:
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    response = np.zeros((8, 8), dtype=np.float32)
    response[2:5, 3:6] = 1.0

    received = {}

    class InstructionAwareManager:
        def select(self, features, instruction: str | None = None) -> str:
            received["instruction"] = instruction
            return "point_box"

    pipeline = InstructionFocusSamPipeline(
        manager=InstructionAwareManager(),
        sam_executor=MockSamExecutor(),
    )

    result = pipeline.run(image=image, focus_map=response, instruction="a polyp")

    assert received["instruction"] == "a polyp"
    assert result.action == "point_box"


def test_centroid_manager_round_trips_through_json(tmp_path: Path) -> None:
    rows = [
        {"mean_value": 0.1, "component_count": 1.0},
        {"mean_value": 0.9, "component_count": 4.0},
    ]
    labels = ["point", "box"]
    manager = CentroidManager(("mean_value", "component_count")).fit(rows, labels)
    path = tmp_path / "centroid_manager.json"

    save_centroid_manager_json(path, manager)
    loaded = load_centroid_manager_json(path)

    assert loaded.select({"mean_value": 0.11, "component_count": 1.0}) == "point"
    assert loaded.select({"mean_value": 0.88, "component_count": 4.0}) == "box"


def test_centroid_manager_uses_standardized_feature_distance(tmp_path: Path) -> None:
    rows = [
        {"small_feature": 0.0, "large_feature": 1000.0},
        {"small_feature": 1.0, "large_feature": 0.0},
    ]
    labels = ["point", "box"]
    manager = CentroidManager(("small_feature", "large_feature")).fit(rows, labels)
    path = tmp_path / "centroid_manager_scaled.json"

    save_centroid_manager_json(path, manager)
    loaded = load_centroid_manager_json(path)

    assert loaded.select({"small_feature": 0.0, "large_feature": 100.0}) == "point"
