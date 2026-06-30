from __future__ import annotations

import numpy as np

from instruction_focus_sam.prompt_skills import BoxSkill, PointBoxSkill, PointSkill


def _focus_blob() -> np.ndarray:
    response = np.zeros((8, 8), dtype=np.float32)
    response[2:5, 3:6] = 1.0
    return response


def test_point_skill_uses_shared_focus_component_centroid() -> None:
    prompt = PointSkill(threshold=0.5).build(_focus_blob(), image_shape=(80, 80))

    assert prompt.kind == "point"
    assert prompt.point is not None
    assert prompt.point == (45.0, 35.0)
    assert prompt.box is None


def test_box_skill_uses_shared_focus_component_bounds() -> None:
    prompt = BoxSkill(threshold=0.5, expand_ratio=0.1).build(_focus_blob(), image_shape=(80, 80))

    assert prompt.kind == "box"
    assert prompt.point is None
    assert prompt.box == (27.0, 17.0, 63.0, 53.0)


def test_point_box_skill_combines_point_and_box_from_same_focus_map() -> None:
    prompt = PointBoxSkill(threshold=0.5, expand_ratio=0.1).build(_focus_blob(), image_shape=(80, 80))

    assert prompt.kind == "point_box"
    assert prompt.point == (45.0, 35.0)
    assert prompt.box == (27.0, 17.0, 63.0, 53.0)
