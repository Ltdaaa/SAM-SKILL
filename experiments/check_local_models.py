from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from instruction_focus_sam.local_models import LocalModelRegistry


def main() -> None:
    manifest = PROJECT_ROOT / "configs" / "local_models.json"
    if not manifest.exists():
        raise SystemExit("Missing configs/local_models.json. Copy configs/local_models.example.json first.")

    registry = LocalModelRegistry.load(manifest)
    report = {
        "available": registry.available(PROJECT_ROOT),
        "missing": registry.missing(PROJECT_ROOT),
        "manifest": str(manifest),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
