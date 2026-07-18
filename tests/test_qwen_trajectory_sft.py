from __future__ import annotations

from instruction_focus_sam.qwen_trajectory_sft import (
    build_round1_supervision_rows,
    build_round2_supervision_rows,
    map_round2_action_to_family,
)


def _trajectory_row(
    *,
    dataset_name: str = "kvasir",
    image_id: str = "img1",
    round1_variant: str,
    round1_action: str,
    round2_action: str,
    round2_iou: float,
) -> dict[str, object]:
    return {
        "dataset_name": dataset_name,
        "image_id": image_id,
        "text_instruction": "a polyp",
        "round1_step": {
            "prompt_variant": round1_variant,
            "action_type": round1_action,
            "mask_area_ratio": 0.2,
        },
        "round2_step": {
            "action_type": round2_action,
            "mask_area_ratio": 0.15,
        },
        "focus_artifact": {"focus_map_path": "focus.npy"},
        "feedback": {"feedback_type": "over_segmented"},
        "final_outcome": {"round2_iou": round2_iou},
    }


def test_map_round2_action_to_family_collapses_raw_actions() -> None:
    assert map_round2_action_to_family("keep_round1") == "keep"
    assert map_round2_action_to_family("add_pos_points") == "add_pos_points"
    assert map_round2_action_to_family("add_neg_points") == "add_neg_points"
    assert map_round2_action_to_family("add_mixed_points") == "add_pos_neg_points"
    assert map_round2_action_to_family("tighten_box") == "refine_box"


def test_build_round1_supervision_rows_uses_best_canonical_action_per_image() -> None:
    rows = [
        _trajectory_row(round1_variant="point_center", round1_action="point", round2_action="keep_round1", round2_iou=0.41),
        _trajectory_row(round1_variant="box_tight", round1_action="box", round2_action="keep_round1", round2_iou=0.73),
        _trajectory_row(round1_variant="point_box_center_tight", round1_action="point_box", round2_action="keep_round1", round2_iou=0.66),
        _trajectory_row(round1_variant="point_wrong_far", round1_action="point", round2_action="keep_round1", round2_iou=0.99),
    ]

    supervision = build_round1_supervision_rows(rows)

    assert len(supervision) == 1
    assert supervision[0]["target_action"] == "box"
    assert supervision[0]["state_id"] == "kvasir::img1"


def test_build_round2_supervision_rows_keeps_best_branch_per_state() -> None:
    rows = [
        _trajectory_row(round1_variant="point_center", round1_action="point", round2_action="add_neg_point", round2_iou=0.62),
        _trajectory_row(round1_variant="point_center", round1_action="point", round2_action="add_neg_points", round2_iou=0.71),
        _trajectory_row(round1_variant="box_tight", round1_action="box", round2_action="keep_round1", round2_iou=0.55),
        _trajectory_row(round1_variant="point_wrong_far", round1_action="point", round2_action="add_pos_point", round2_iou=0.99),
    ]

    supervision = build_round2_supervision_rows(rows)

    assert len(supervision) == 2
    labels = {row["state_id"]: row["target_action"] for row in supervision}
    assert labels["kvasir::img1::point_center"] == "add_neg_points"
    assert labels["kvasir::img1::box_tight"] == "keep"
