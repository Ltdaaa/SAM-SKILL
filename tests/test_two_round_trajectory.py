from __future__ import annotations

from instruction_focus_sam.two_round_trajectory import (
    RoundStepRecord,
    TwoRoundTrajectoryRecord,
    classify_feedback,
)


def test_classify_feedback_reports_under_segmented() -> None:
    feedback = classify_feedback(missing_area_ratio=0.12, extra_area_ratio=0.01, epsilon=0.02)
    assert feedback.feedback_type == "under_segmented"


def test_two_round_trajectory_record_captures_rounds_and_delta() -> None:
    record = TwoRoundTrajectoryRecord(
        trajectory_id="t1",
        dataset_name="kvasir",
        image_id="img1",
        image_path="images/img1.jpg",
        gt_mask_path="masks/img1.png",
        text_instruction="a polyp",
        text_template_type="category",
        target_class="polyp",
        focus_artifact={"focus_map_path": "focus/img1.npy"},
        target_meta={"gt_area_ratio": 0.1},
        round1_step=RoundStepRecord(
            step_index=1,
            action_type="point",
            prompt_variant="point_center",
            prompt_params={},
            sam_mask_path="m1.npy",
            iou=0.40,
            dice=0.57,
            mask_area_ratio=0.1,
        ),
        round2_step=RoundStepRecord(
            step_index=2,
            action_type="add_pos_point",
            prompt_variant="repair_missing_center",
            prompt_params={},
            sam_mask_path="m2.npy",
            iou=0.71,
            dice=0.82,
            mask_area_ratio=0.15,
        ),
        feedback={"feedback_type": "under_segmented"},
        final_outcome={"delta_iou": 0.31, "outcome_tag": "improved"},
    )
    assert record.final_outcome["outcome_tag"] == "improved"
