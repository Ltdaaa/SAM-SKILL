from __future__ import annotations

import json
from pathlib import Path

from experiments.run_full_chain_smoke import main as smoke_main


def test_full_chain_smoke_writes_result_json(tmp_path: Path, monkeypatch) -> None:
    out_dir = tmp_path / "out"
    policy_dir = Path("C:/Users/10084/Desktop/skill-guard_xin/instruction_focus_sam/outputs/visual_executor_smoke_2026-06-16")
    monkeypatch.setenv("PYTHONPATH", "")
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_full_chain_smoke.py",
            "--force-mock-frontend",
            "--policy-dir",
            str(policy_dir),
            "--out-dir",
            str(out_dir),
            "--instruction",
            "a polyp",
        ],
    )

    smoke_main()

    payload = json.loads((out_dir / "result.json").read_text(encoding="utf-8"))
    assert payload["frontend_type"] == "mock"
    assert payload["round1_action"] in {"point", "point_box"}
    assert payload["round2_action"] in {"keep", "add_pos_point"}
