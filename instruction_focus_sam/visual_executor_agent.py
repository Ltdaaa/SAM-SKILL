from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from .visual_executor import VisualExecutorPolicy, load_visual_executor_policy


@dataclass
class VisualExecutorAgent:
    round1_policy: VisualExecutorPolicy
    round2_policy: VisualExecutorPolicy

    def select_round1(self, features: Mapping[str, float], instruction: str | None = None) -> str:
        return self.round1_policy.predict(features)

    def select_round2(self, features: Mapping[str, float], instruction: str | None = None) -> str:
        return self.round2_policy.predict(features)

    @classmethod
    def load(cls, root: Path) -> "VisualExecutorAgent":
        root = Path(root)
        return cls(
            round1_policy=load_visual_executor_policy(root / "round1_policy.json"),
            round2_policy=load_visual_executor_policy(root / "round2_policy.json"),
        )
