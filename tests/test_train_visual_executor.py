from __future__ import annotations

import json
from pathlib import Path

from experiments.train_visual_executor import train_from_sft_dir


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_train_from_sft_dir_writes_round_policies(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "sft"
    out_dir = tmp_path / "out"
    dataset_dir.mkdir()
    rows = [
        {"stage": "round1", "features": {"area": 0.01}, "target_action": "point"},
        {"stage": "round1", "features": {"area": 0.90}, "target_action": "box"},
        {"stage": "round2", "features": {"missing": 0.70, "extra": 0.0}, "target_action": "add_pos_point"},
        {"stage": "round2", "features": {"missing": 0.0, "extra": 0.80}, "target_action": "add_neg_point"},
    ]
    for split in ("train", "val", "test"):
        _write_jsonl(dataset_dir / f"{split}.jsonl", rows)

    summary = train_from_sft_dir(
        dataset_dir=dataset_dir,
        out_dir=out_dir,
        epochs=50,
        learning_rate=0.2,
        seed=11,
    )

    assert (out_dir / "round1_policy.json").exists()
    assert (out_dir / "round2_policy.json").exists()
    assert (out_dir / "summary.json").exists()
    assert summary["round1"]["train"]["sample_count"] == 2
    assert summary["round2"]["train"]["sample_count"] == 2
