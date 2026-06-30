from __future__ import annotations

import pytest

from instruction_focus_sam.batch_summary import summarize_rows


def test_summarize_rows_reports_mean_iou_and_action_match_rate() -> None:
    rows = [
        {
            "manager_action": "box",
            "oracle_action": "box",
            "gt_iou": 0.3,
            "action_iou": {"point": 0.1, "box": 0.3, "point_box": 0.2},
            "mask_area_ratio": 0.6,
            "gt_area_ratio": 0.2,
        },
        {
            "manager_action": "point",
            "oracle_action": "point_box",
            "gt_iou": 0.4,
            "action_iou": {"point": 0.2, "box": 0.1, "point_box": 0.5},
            "mask_area_ratio": 0.7,
            "gt_area_ratio": 0.3,
        },
    ]

    summary = summarize_rows(rows)

    assert summary["sample_count"] == 2
    assert summary["mean_manager_iou"] == pytest.approx(0.35)
    assert summary["mean_oracle_iou"] == pytest.approx(0.4)
    assert summary["manager_oracle_match_rate"] == pytest.approx(0.5)
    assert summary["oracle_action_counts"] == {"box": 1, "point_box": 1}
    assert summary["mean_mask_area_ratio"] == pytest.approx(0.65)
