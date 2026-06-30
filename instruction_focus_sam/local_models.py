from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelAsset:
    name: str
    path: str
    source: str = ""
    note: str = ""

    def resolve(self, project_root: Path) -> Path:
        raw = Path(self.path)
        return raw if raw.is_absolute() else project_root / raw

    def exists(self, project_root: Path) -> bool:
        return self.resolve(project_root).exists()


class LocalModelRegistry:
    def __init__(self, assets: list[ModelAsset]) -> None:
        self.assets = {asset.name: asset for asset in assets}

    @classmethod
    def load(cls, manifest_path: Path) -> "LocalModelRegistry":
        payload = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        assets = [ModelAsset(**item) for item in payload.get("models", [])]
        return cls(assets)

    def require(self, name: str) -> ModelAsset:
        try:
            return self.assets[name]
        except KeyError as exc:
            raise KeyError(f"unknown local model asset: {name}") from exc

    def available(self, project_root: Path) -> list[str]:
        return [name for name, asset in self.assets.items() if asset.exists(project_root)]

    def missing(self, project_root: Path) -> list[str]:
        return [name for name, asset in self.assets.items() if not asset.exists(project_root)]
