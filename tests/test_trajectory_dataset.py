from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from instruction_focus_sam.prompt_skills import Prompt
from instruction_focus_sam.trajectory_dataset import (
    DatasetArtifacts,
    PromptTrialRecord,
    PromptTrialSpec,
    TrajectoryCaseRecord,
    TrajectoryDatasetWriter,
    compute_target_meta,
    dice_score,
    generate_standard_prompt_specs,
    load_existing_case_ids,
    summarize_case_outcome,
)


def _build_gt_mask() -> np.ndarray:
    mask = np.zeros((100, 100), dtype=bool)
    mask[20:60, 30:70] = True
    return mask


def test_generate_standard_prompt_specs_covers_expected_skills_and_quality_tags() -> None:
    gt_mask = _build_gt_mask()

    specs = generate_standard_prompt_specs(gt_mask, image_shape=gt_mask.shape)

    variants = {spec.prompt_variant for spec in specs}
    skill_types = {spec.skill_type for spec in specs}
    quality_tags = {spec.prompt_quality_tag for spec in specs}

    assert {"point", "box", "point_box"} <= skill_types
    assert {"correct", "near_correct", "wrong"} <= quality_tags
    assert "point_center" in variants
    assert "multi_point_inside" in variants
    assert "box_wrong" in variants
    assert "point_box_wrong_point_tight" in variants
    multi_point = next(spec for spec in specs if spec.prompt_variant == "multi_point_inside")
    assert multi_point.prompt.points is not None
    assert len(multi_point.prompt.points) >= 2


def test_compute_target_meta_counts_disconnected_components() -> None:
    gt_mask = np.zeros((20, 20), dtype=bool)
    gt_mask[2:5, 2:5] = True
    gt_mask[12:16, 12:16] = True

    meta = compute_target_meta(gt_mask)

    assert meta["component_count"] == 2.0


def test_summarize_case_outcome_marks_best_and_worst_trials() -> None:
    trials = [
        PromptTrialRecord(
            trial_id="t1",
            case_id="c1",
            skill_type="point",
            prompt_variant="point_center",
            prompt_quality_tag="correct",
            prompt_params={"point": [50.0, 40.0]},
            sam_mask_path="masks/t1.npy",
            iou=0.91,
            dice=0.95,
            mask_area_ratio=0.16,
            outcome_tag="best",
        ),
        PromptTrialRecord(
            trial_id="t2",
            case_id="c1",
            skill_type="box",
            prompt_variant="box_medium_expand",
            prompt_quality_tag="near_correct",
            prompt_params={"box": [25.0, 15.0, 75.0, 65.0]},
            sam_mask_path="masks/t2.npy",
            iou=0.42,
            dice=0.59,
            mask_area_ratio=0.30,
            outcome_tag="acceptable",
        ),
        PromptTrialRecord(
            trial_id="t3",
            case_id="c1",
            skill_type="point",
            prompt_variant="point_wrong_far",
            prompt_quality_tag="wrong",
            prompt_params={"point": [5.0, 5.0]},
            sam_mask_path="masks/t3.npy",
            iou=0.0,
            dice=0.0,
            mask_area_ratio=0.01,
            outcome_tag="failure",
        ),
    ]

    outcome = summarize_case_outcome(trials)

    assert outcome["best_trial_id"] == "t1"
    assert outcome["worst_trial_id"] == "t3"
    assert outcome["best_skill_type"] == "point"
    assert outcome["oracle_iou"] == 0.91
    assert outcome["successful_trials"] == ["t1", "t2"]
    assert outcome["failed_trials"] == ["t3"]


def test_dataset_writer_persists_manifest_case_trial_and_artifacts(tmp_path: Path) -> None:
    writer = TrajectoryDatasetWriter(tmp_path)
    writer.write_manifest({"dataset_name": "prompt_trajectory_dataset", "version": 1})

    focus_map = np.linspace(0.0, 1.0, 100, dtype=np.float32).reshape(10, 10)
    predicted_mask = _build_gt_mask()
    prompt = Prompt(kind="point", point=(50.0, 40.0))
    spec = PromptTrialSpec(
        skill_type="point",
        prompt_variant="point_center",
        prompt_quality_tag="correct",
        prompt=prompt,
    )
    trial = PromptTrialRecord(
        trial_id="case-1__point_center",
        case_id="case-1",
        skill_type="point",
        prompt_variant="point_center",
        prompt_quality_tag="correct",
        prompt_params={"point": [50.0, 40.0]},
        sam_mask_path="",
        iou=0.9,
        dice=0.94,
        mask_area_ratio=0.16,
        outcome_tag="best",
    )
    case = TrajectoryCaseRecord(
        case_id="case-1",
        image_id="img-1",
        image_path="images/img-1.jpg",
        gt_mask_path="masks/img-1.jpg",
        text_instruction="a polyp",
        text_template_type="category",
        focus_artifact={},
        target_meta=compute_target_meta(_build_gt_mask()),
        trial_ids=[trial.trial_id],
        final_outcome={"best_trial_id": trial.trial_id, "worst_trial_id": trial.trial_id, "best_skill_type": "point"},
    )

    artifacts = writer.write_case(
        case=case,
        trials=[trial],
        focus_map=focus_map,
        trial_masks={trial.trial_id: predicted_mask},
        preview_items=[DatasetArtifacts(trial_id=trial.trial_id, prompt=spec.prompt, predicted_mask=predicted_mask)],
        image=np.zeros((100, 100, 3), dtype=np.uint8),
        gt_mask=_build_gt_mask(),
    )

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    case_row = json.loads((tmp_path / "cases.jsonl").read_text(encoding="utf-8").strip())
    trial_row = json.loads((tmp_path / "trials.jsonl").read_text(encoding="utf-8").strip())

    assert manifest["dataset_name"] == "prompt_trajectory_dataset"
    assert case_row["case_id"] == "case-1"
    assert trial_row["trial_id"] == trial.trial_id
    assert (tmp_path / artifacts.focus_map_path).exists()
    assert (tmp_path / artifacts.mask_paths[trial.trial_id]).exists()
    assert (tmp_path / artifacts.preview_paths[trial.trial_id]).exists()


def test_load_existing_case_ids_reads_written_cases(tmp_path: Path) -> None:
    writer = TrajectoryDatasetWriter(tmp_path)
    writer.write_manifest({"dataset_name": "prompt_trajectory_dataset", "version": 1})
    gt_mask = _build_gt_mask()
    trial = PromptTrialRecord(
        trial_id="case-1__point_center",
        case_id="case-1",
        skill_type="point",
        prompt_variant="point_center",
        prompt_quality_tag="correct",
        prompt_params={"point": [50.0, 40.0]},
        sam_mask_path="",
        iou=0.9,
        dice=0.94,
        mask_area_ratio=0.16,
        outcome_tag="best",
    )
    case = TrajectoryCaseRecord(
        case_id="case-1",
        image_id="img-1",
        image_path="images/img-1.jpg",
        gt_mask_path="masks/img-1.jpg",
        text_instruction="a polyp",
        text_template_type="category",
        focus_artifact={},
        target_meta=compute_target_meta(gt_mask),
        trial_ids=[trial.trial_id],
        final_outcome={"best_trial_id": trial.trial_id, "worst_trial_id": trial.trial_id, "best_skill_type": "point"},
    )

    writer.write_case(
        case=case,
        trials=[trial],
        focus_map=np.ones((10, 10), dtype=np.float32),
        trial_masks={trial.trial_id: gt_mask},
        preview_items=[],
        image=np.zeros((100, 100, 3), dtype=np.uint8),
        gt_mask=gt_mask,
    )

    assert load_existing_case_ids(tmp_path) == {"case-1"}


def test_dice_score_computes_without_full_frame_logical_temporaries(monkeypatch) -> None:
    predicted = np.zeros((8, 8), dtype=bool)
    target = np.zeros((8, 8), dtype=bool)
    predicted[1:5, 2:6] = True
    target[2:6, 3:7] = True

    def _unexpected(*args, **kwargs):
        raise AssertionError("full-frame logical temporary should not be used")

    monkeypatch.setattr(np, "logical_and", _unexpected)

    score = dice_score(predicted, target)

    assert score == pytest.approx(18.0 / 32.0)
