from __future__ import annotations

import json
from pathlib import Path

from instruction_focus_sam.local_models import LocalModelRegistry, ModelAsset


def test_model_asset_resolves_relative_path(tmp_path: Path) -> None:
    weight = tmp_path / "models" / "sam" / "sam_vit_b_01ec64.pth"
    weight.parent.mkdir(parents=True)
    weight.write_bytes(b"fake")

    asset = ModelAsset(name="sam_vit_b", path="models/sam/sam_vit_b_01ec64.pth")

    assert asset.resolve(tmp_path) == weight
    assert asset.exists(tmp_path)


def test_local_model_registry_loads_manifest_and_reports_missing(tmp_path: Path) -> None:
    existing = tmp_path / "models" / "dinov3" / "model.safetensors"
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"fake")
    manifest = tmp_path / "configs" / "local_models.json"
    manifest.parent.mkdir()
    manifest.write_text(
        json.dumps(
            {
                "models": [
                    {"name": "dinov3", "path": "models/dinov3/model.safetensors"},
                    {"name": "clip", "path": "models/clip/model.bin"},
                ]
            }
        ),
        encoding="utf-8",
    )

    registry = LocalModelRegistry.load(manifest)

    assert registry.require("dinov3").resolve(tmp_path) == existing
    assert registry.available(tmp_path) == ["dinov3"]
    assert registry.missing(tmp_path) == ["clip"]


def test_local_model_registry_accepts_utf8_bom_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "local_models.json"
    manifest.write_text('{"models": []}', encoding="utf-8-sig")

    registry = LocalModelRegistry.load(manifest)

    assert registry.available(tmp_path) == []
