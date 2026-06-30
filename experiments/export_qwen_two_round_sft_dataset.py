from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from instruction_focus_sam.qwen_trajectory_sft import export_two_round_sft_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trajectory-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "mixed_two_round_full_2026-06-10",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "qwen_two_round_sft_dataset",
    )
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = export_two_round_sft_dataset(
        trajectory_dir=args.trajectory_dir,
        out_dir=args.out_dir,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
