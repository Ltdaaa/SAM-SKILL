from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from instruction_focus_sam.visual_executor import (
    build_visual_executor_examples_from_sft,
    evaluate_visual_executor,
    save_visual_executor_policy,
    train_visual_executor,
)


def train_from_sft_dir(
    *,
    dataset_dir: Path,
    out_dir: Path,
    epochs: int = 300,
    learning_rate: float = 0.05,
    l2: float = 1e-4,
    seed: int = 42,
) -> dict[str, object]:
    dataset_dir = Path(dataset_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_examples = {
        split: build_visual_executor_examples_from_sft(dataset_dir / f"{split}.jsonl")
        for split in ("train", "val", "test")
    }
    summary: dict[str, object] = {
        "dataset_dir": str(dataset_dir),
        "out_dir": str(out_dir),
        "epochs": int(epochs),
        "learning_rate": float(learning_rate),
        "l2": float(l2),
        "seed": int(seed),
    }
    for stage in ("round1", "round2"):
        policy = train_visual_executor(
            split_examples["train"],
            stage=stage,
            epochs=epochs,
            learning_rate=learning_rate,
            l2=l2,
            seed=seed,
        )
        save_visual_executor_policy(out_dir / f"{stage}_policy.json", policy)
        summary[stage] = {
            split: evaluate_visual_executor(policy, examples)
            for split, examples in split_examples.items()
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, default=PROJECT_ROOT / "outputs" / "qwen_two_round_sft_full_2026-06-12")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "visual_executor")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = train_from_sft_dir(
        dataset_dir=args.dataset_dir,
        out_dir=args.out_dir,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        l2=args.l2,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
