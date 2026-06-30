from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Protocol

import numpy as np

from .focus import focus_statistics
from .prompt_skills import Prompt, build_prompt
from .sam_executor import SamExecutor


class Manager(Protocol):
    def select(self, features: Mapping[str, float], instruction: str | None = None) -> str:
        ...


FeatureExtractor = Callable[[np.ndarray, np.ndarray | None, float], Mapping[str, float]]


def default_feature_extractor(
    focus_map: np.ndarray,
    dense_features: np.ndarray | None,
    threshold: float,
) -> Mapping[str, float]:
    return focus_statistics(focus_map, threshold=threshold)


@dataclass(frozen=True)
class PipelineResult:
    action: str
    prompt: Prompt
    mask: np.ndarray
    focus_features: Mapping[str, float]
    predicted_iou: float
    stability_score: float


@dataclass(frozen=True)
class InstructionFocusSamPipeline:
    manager: Manager
    sam_executor: SamExecutor
    threshold: float = 0.5
    feature_extractor: FeatureExtractor = default_feature_extractor

    def run(
        self,
        image: np.ndarray,
        focus_map: np.ndarray,
        dense_features: np.ndarray | None = None,
        instruction: str | None = None,
    ) -> PipelineResult:
        features = self.feature_extractor(focus_map, dense_features, self.threshold)
        action = self.manager.select(features, instruction=instruction)
        prompt = build_prompt(action, focus_map, image_shape=image.shape[:2])
        sam_result = self.sam_executor.segment(image, prompt)
        return PipelineResult(
            action=action,
            prompt=prompt,
            mask=sam_result.mask,
            focus_features=features,
            predicted_iou=sam_result.predicted_iou,
            stability_score=sam_result.stability_score,
        )
