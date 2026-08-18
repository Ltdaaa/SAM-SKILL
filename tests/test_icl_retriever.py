from __future__ import annotations

import json

import numpy as np
import pytest

from instruction_focus_sam.icl_retriever import (
    RetrievalConfig,
    TrajectoryLibrary,
    format_icl_examples,
)


def _trajectory_row(trajectory_id: str, instruction: str, target: str, delta: float) -> dict:
    return {
        "trajectory_id": trajectory_id,
        "dataset_name": "voc",
        "image_id": trajectory_id,
        "image_path": f"images/{trajectory_id}.jpg",
        "text_instruction": instruction,
        "target_class": target,
        "round1_step": {"action_type": "box", "iou": 0.4},
        "round2_step": {"action_type": "add_pos_point", "iou": 0.4 + delta},
        "feedback": {"feedback_type": "under_segmented"},
        "final_outcome": {
            "round1_iou": 0.4,
            "round2_iou": 0.4 + delta,
            "delta_iou": delta,
            "outcome_tag": "improved" if delta > 0 else "unchanged",
        },
    }


def _write_jsonl(path, rows) -> None:
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8",
    )


def test_library_loads_examples_from_jsonl(tmp_path) -> None:
    jsonl = tmp_path / "trajectories.jsonl"
    _write_jsonl(jsonl, [_trajectory_row("t1", "segment aeroplane", "aeroplane", 0.34)])

    library = TrajectoryLibrary.from_jsonl(jsonl)

    assert len(library) == 1
    example = library.examples[0]
    assert example.text_instruction == "segment aeroplane"
    assert example.delta_iou == pytest.approx(0.34)
    assert example.round2_action == "add_pos_point"


def test_retrieve_uses_dual_channel_similarity(tmp_path) -> None:
    jsonl = tmp_path / "trajectories.jsonl"
    _write_jsonl(
        jsonl,
        [
            _trajectory_row("plane", "segment aeroplane", "aeroplane", 0.3),
            _trajectory_row("cat", "segment cat", "cat", 0.1),
        ],
    )
    library = TrajectoryLibrary.from_jsonl(jsonl, config=RetrievalConfig(top_k=1, image_weight=0.5))
    # 按样例 id 赋嵌入，与库内排序无关
    library.image_embeddings = np.array(
        [[1.0, 0.0] if ex.trajectory_id == "plane" else [0.0, 1.0] for ex in library.examples],
        dtype=np.float32,
    )
    library.text_embeddings = np.array(
        [[1.0, 0.0] if ex.trajectory_id == "plane" else [0.0, 1.0] for ex in library.examples],
        dtype=np.float32,
    )

    retrieved = library.retrieve(
        image_embedding=np.array([1.0, 0.0], dtype=np.float32),
        text_embedding=np.array([1.0, 0.0], dtype=np.float32),
    )

    assert len(retrieved) == 1
    assert retrieved[0].example.trajectory_id == "plane"
    assert retrieved[0].similarity == pytest.approx(1.0)
    assert retrieved[0].image_similarity == pytest.approx(1.0)
    assert retrieved[0].text_similarity == pytest.approx(1.0)


def test_retrieve_without_embeddings_falls_back_to_order(tmp_path) -> None:
    jsonl = tmp_path / "trajectories.jsonl"
    _write_jsonl(
        jsonl,
        [
            _trajectory_row("a", "segment a", "a", 0.1),
            _trajectory_row("b", "segment b", "b", 0.2),
        ],
    )
    library = TrajectoryLibrary.from_jsonl(jsonl, config=RetrievalConfig(top_k=1))

    retrieved = library.retrieve()

    assert [item.example.trajectory_id for item in retrieved] == ["a"]


def test_format_icl_examples_includes_rich_details(tmp_path) -> None:
    jsonl = tmp_path / "trajectories.jsonl"
    _write_jsonl(jsonl, [_trajectory_row("t1", "segment aeroplane", "aeroplane", 0.34)])
    library = TrajectoryLibrary.from_jsonl(jsonl)
    retrieved = library.retrieve()

    text = format_icl_examples(retrieved)

    assert "示范样例1" in text
    assert "segment aeroplane" in text
    assert "aeroplane" in text
    assert "under_segmented" in text
    assert "add_pos_point" in text
    assert "+0.34" in text
    assert "images/t1.jpg" in text


def test_build_index_uses_injected_embedders(tmp_path) -> None:
    jsonl = tmp_path / "trajectories.jsonl"
    _write_jsonl(
        jsonl,
        [
            _trajectory_row("a", "segment a", "a", 0.1),
            _trajectory_row("b", "segment b", "b", 0.2),
        ],
    )
    library = TrajectoryLibrary.from_jsonl(jsonl)
    library.build_index(
        image_embedder=lambda path: np.array([1.0, 0.0]) if "a" in path else np.array([0.0, 1.0]),
        text_embedder=lambda text: np.array([1.0, 0.0]) if "a" in text else np.array([0.0, 1.0]),
    )

    retrieved = library.retrieve(image_embedding=np.array([1.0, 0.0]), text_embedding=np.array([1.0, 0.0]))

    assert retrieved[0].example.trajectory_id == "a"


def _candidate_row(image_id: str, candidate: str, action: str, delta: float) -> dict:
    """新版多候选轨迹行（voc_extended_r2_candidates 格式）。"""
    return {
        "trajectory_id": f"extended_{image_id}_{candidate}",
        "dataset_name": "voc",
        "image_id": image_id,
        "image_path": f"data/VOCdevkit/VOC2012/JPEGImages/{image_id}.jpg",
        "target_class": "person",
        "instruction": "segment the person",
        "candidate_name": candidate,
        "round1_step": {"prompt_variant": "owlvit_top1_box_extended", "iou": 0.86},
        "round2_step": {"action_type": action, "iou": 0.86 + delta},
        "final_outcome": {"round1_iou": 0.86, "round2_iou": 0.86 + delta, "delta_iou": delta},
    }


def test_new_schema_rows_group_by_image_with_all_candidates(tmp_path) -> None:
    jsonl = tmp_path / "trajectories.jsonl"
    _write_jsonl(
        jsonl,
        [
            _candidate_row("2007_001", "pos_1", "add_pos_point", -0.005),
            _candidate_row("2007_001", "neg_1", "add_neg_point", 0.02),
            _candidate_row("2007_001", "tight_1", "tighten_box", 0.10),
            _candidate_row("2007_002", "pos_1", "add_pos_point", 0.30),
        ],
    )

    library = TrajectoryLibrary.from_jsonl(jsonl)

    # 4 行聚成 2 张图片
    assert len(library) == 2
    example = next(ex for ex in library.examples if ex.image_id == "2007_001")
    assert example.text_instruction == "segment the person"  # instruction 字段回退
    assert len(example.candidates) == 3
    # tighten_box 映射到 refine_box 家族且 ΔIoU 最高 → 最优选择
    actions = [c.action for c in example.candidates]
    assert actions[0] == "refine_box"
    assert example.round2_action == "refine_box"
    assert example.delta_iou == pytest.approx(0.10)
    assert example.outcome_tag == "improved"


def test_format_grouped_example_lists_every_candidate(tmp_path) -> None:
    jsonl = tmp_path / "trajectories.jsonl"
    _write_jsonl(
        jsonl,
        [
            _candidate_row("2007_001", "pos_1", "add_pos_point", -0.005),
            _candidate_row("2007_001", "tight_1", "tighten_box", 0.10),
        ],
    )
    library = TrajectoryLibrary.from_jsonl(jsonl)
    text = format_icl_examples(library.retrieve())

    assert "各候选动作的真实结果" in text
    assert "- refine_box：真实 ΔIoU +0.10（improved）  ← 最优选择" in text
    assert "- add_pos_point：真实 ΔIoU -0.01（degraded）" in text or "- add_pos_point：真实 ΔIoU -0.00" in text
    assert "segment the person" in text
