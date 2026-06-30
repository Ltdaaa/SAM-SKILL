from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .prompt_skills import Prompt


@dataclass(frozen=True)
class SamResult:
    mask: np.ndarray
    predicted_iou: float
    stability_score: float


class SamExecutor(Protocol):
    def segment(self, image: np.ndarray, prompt: Prompt) -> SamResult:
        ...

    def reset_image(self) -> None:
        ...


@dataclass(frozen=True)
class MockSamExecutor:
    """Deterministic executor for tests and smoke experiments without SAM weights."""

    point_radius: int = 6

    def segment(self, image: np.ndarray, prompt: Prompt) -> SamResult:
        height, width = image.shape[:2]
        mask = np.zeros((height, width), dtype=bool)
        points = list(prompt.points or ())
        if prompt.point is not None:
            points.append(prompt.point)
        negative_points = list(prompt.negative_points or ())
        if prompt.box is not None:
            x1, y1, x2, y2 = [int(round(value)) for value in prompt.box]
            x1 = max(0, min(width, x1))
            x2 = max(0, min(width, x2))
            y1 = max(0, min(height, y1))
            y2 = max(0, min(height, y2))
            mask[y1:y2, x1:x2] = True
        if points and prompt.box is None:
            yy, xx = np.ogrid[:height, :width]
            for cx, cy in points:
                mask[((xx - cx) ** 2 + (yy - cy) ** 2) <= self.point_radius**2] = True
        if points and prompt.box is not None:
            # The point confirms the selected box in the mock path.
            mask = mask.copy()
        if negative_points:
            yy, xx = np.ogrid[:height, :width]
            for cx, cy in negative_points:
                mask[((xx - cx) ** 2 + (yy - cy) ** 2) <= self.point_radius**2] = False
        score = float(min(1.0, max(0.0, mask.mean() * 4.0)))
        return SamResult(mask=mask, predicted_iou=score, stability_score=0.9 if mask.any() else 0.0)

    def reset_image(self) -> None:
        return None
