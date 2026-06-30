from __future__ import annotations

from pathlib import Path

import numpy as np

from instruction_focus_sam.two_round_trajectory import (
    RoundStepRecord,
    TwoRoundTrajectoryRecord,
    TwoRoundTrajectoryWriter,
    build_feedback_from_masks,
    summarize_two_round_outcome,
)
from instruction_focus_sam.prompt_skills import Prompt


def test_build_feedback_from_masks_detects_missing_and_extra_regions() -> None:
    gt = np.zeros((8, 8), dtype=bool)
    pred = np.zeros((8, 8), dtype=bool)
    gt[2:6, 2:6] = True
    pred[3:7, 3:7] = True
    feedback = build_feedback_from_masks(predicted_mask=pred, gt_mask=gt)
    assert feedback.feedback_type == "mixed_error"


def test_two_round_writer_persists_round1_round2_and_summary(tmp_path: Path) -> None:
    writer = TwoRoundTrajectoryWriter(tmp_path)
    writer.write_manifest({"dataset_name": "mixed_two_round"})
    round1 = RoundStepRecord(1, "point", "point_center", {"point": [10.0, 10.0]}, "", 0.4, 0.55, 0.1)
    round2 = RoundStepRecord(2, "add_pos_point", "repair_missing_center", {"point": [11.0, 11.0]}, "", 0.7, 0.8, 0.15)
    record = TwoRoundTrajectoryRecord(
        trajectory_id="traj-1",
        dataset_name="kvasir",
        image_id="img-1",
        image_path="images/img-1.jpg",
        gt_mask_path="masks/img-1.png",
        text_instruction="a polyp",
        text_template_type="category",
        target_class="polyp",
        focus_artifact={},
        target_meta={"gt_area_ratio": 0.1},
        round1_step=round1,
        round2_step=round2,
        feedback={"feedback_type": "under_segmented"},
        final_outcome=summarize_two_round_outcome(round1, round2),
    )
    writer.write_trajectory(
        trajectory=record,
        focus_map=np.ones((8, 8), dtype=np.float32),
        round1_prompt=Prompt(kind="point", point=(10.0, 10.0)),
        round1_mask=np.zeros((32, 32), dtype=bool),
        round2_prompt=Prompt(kind="point", point=(11.0, 11.0)),
        round2_mask=np.zeros((32, 32), dtype=bool),
        image=np.zeros((32, 32, 3), dtype=np.uint8),
        gt_mask=np.zeros((32, 32), dtype=bool),
    )
    writer.rebuild_summary()
    assert (tmp_path / "trajectories.jsonl").exists()
    assert (tmp_path / "summary.csv").exists()


def test_two_round_writer_can_skip_preview_generation(tmp_path: Path) -> None:
    writer = TwoRoundTrajectoryWriter(tmp_path)
    writer.write_manifest({"dataset_name": "mixed_two_round"})
    round1 = RoundStepRecord(1, "point", "point_center", {"point": [10.0, 10.0]}, "", 0.4, 0.55, 0.1)
    round2 = RoundStepRecord(2, "add_pos_point", "repair_missing_center", {"point": [11.0, 11.0]}, "", 0.7, 0.8, 0.15)
    record = TwoRoundTrajectoryRecord(
        trajectory_id="traj-2",
        dataset_name="kvasir",
        image_id="img-2",
        image_path="images/img-2.jpg",
        gt_mask_path="masks/img-2.png",
        text_instruction="a polyp",
        text_template_type="category",
        target_class="polyp",
        focus_artifact={},
        target_meta={"gt_area_ratio": 0.1},
        round1_step=round1,
        round2_step=round2,
        feedback={"feedback_type": "under_segmented"},
        final_outcome=summarize_two_round_outcome(round1, round2),
    )
    artifacts = writer.write_trajectory(
        trajectory=record,
        focus_map=np.ones((8, 8), dtype=np.float32),
        round1_prompt=Prompt(kind="point", point=(10.0, 10.0)),
        round1_mask=np.zeros((32, 32), dtype=bool),
        round2_prompt=Prompt(kind="point", point=(11.0, 11.0)),
        round2_mask=np.zeros((32, 32), dtype=bool),
        image=np.zeros((32, 32, 3), dtype=np.uint8),
        gt_mask=np.zeros((32, 32), dtype=bool),
        save_preview=False,
    )

    assert artifacts.preview_path == ""
    assert not any((tmp_path / "previews").iterdir())
