from __future__ import annotations

from pathlib import Path

import numpy as np

from instruction_focus_sam.prompt_skills import Prompt
from instruction_focus_sam.two_round_trajectory import save_two_round_preview


def test_save_two_round_preview_writes_png(tmp_path: Path) -> None:
    save_two_round_preview(
        image=np.zeros((32, 32, 3), dtype=np.uint8),
        focus_map=np.ones((8, 8), dtype=np.float32),
        round1_prompt=Prompt(kind="point", point=(8.0, 8.0)),
        round2_prompt=Prompt(kind="point", point=(10.0, 10.0), negative_points=((20.0, 20.0),)),
        round1_mask=np.zeros((32, 32), dtype=bool),
        round2_mask=np.zeros((32, 32), dtype=bool),
        gt_mask=np.zeros((32, 32), dtype=bool),
        out_path=tmp_path / "preview.png",
    )
    assert (tmp_path / "preview.png").exists()
