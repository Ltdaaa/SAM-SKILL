from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass
class ResumeState:
    epoch_index: int
    completed_steps_in_epoch: int
    train_steps: int
    metrics: dict[str, Any]
    optimizer_state: dict[str, Any]
    cpu_rng_state: torch.Tensor
    cuda_rng_state: torch.Tensor | None


def compute_train_steps(epoch_index: int, completed_steps_in_epoch: int, steps_per_epoch: int) -> int:
    if epoch_index < 0:
        raise ValueError("epoch_index must be non-negative")
    if completed_steps_in_epoch < 0:
        raise ValueError("completed_steps_in_epoch must be non-negative")
    if steps_per_epoch <= 0:
        raise ValueError("steps_per_epoch must be positive")
    return (int(epoch_index) * int(steps_per_epoch)) + int(completed_steps_in_epoch)


def build_epoch_batches(
    row_count: int,
    batch_size: int,
    *,
    seed: int,
    epoch_index: int,
) -> list[list[int]]:
    if row_count < 0:
        raise ValueError("row_count must be non-negative")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if row_count == 0:
        return []
    generator = torch.Generator()
    generator.manual_seed(int(seed) + int(epoch_index))
    indices = torch.randperm(row_count, generator=generator).tolist()
    return [indices[start : start + batch_size] for start in range(0, len(indices), batch_size)]


def trim_completed_batches(batches: list[list[int]], completed_steps_in_epoch: int) -> list[list[int]]:
    if completed_steps_in_epoch <= 0:
        return list(batches)
    if completed_steps_in_epoch >= len(batches):
        return []
    return list(batches[completed_steps_in_epoch:])


def save_resume_state(path: Path, state: ResumeState) -> None:
    payload = {
        "epoch_index": int(state.epoch_index),
        "completed_steps_in_epoch": int(state.completed_steps_in_epoch),
        "train_steps": int(state.train_steps),
        "metrics": dict(state.metrics),
        "optimizer_state": state.optimizer_state,
        "cpu_rng_state": state.cpu_rng_state,
        "cuda_rng_state": state.cuda_rng_state,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def load_resume_state(path: Path) -> ResumeState:
    payload = torch.load(path, map_location="cpu")
    return ResumeState(
        epoch_index=int(payload["epoch_index"]),
        completed_steps_in_epoch=int(payload["completed_steps_in_epoch"]),
        train_steps=int(payload["train_steps"]),
        metrics=dict(payload["metrics"]),
        optimizer_state=dict(payload["optimizer_state"]),
        cpu_rng_state=payload["cpu_rng_state"],
        cuda_rng_state=payload.get("cuda_rng_state"),
    )


def build_adapter_only_resume_state(
    *,
    epoch_index: int,
    completed_steps_in_epoch: int,
    steps_per_epoch: int,
) -> ResumeState:
    return ResumeState(
        epoch_index=int(epoch_index),
        completed_steps_in_epoch=int(completed_steps_in_epoch),
        train_steps=compute_train_steps(epoch_index, completed_steps_in_epoch, steps_per_epoch),
        metrics={"train_steps": compute_train_steps(epoch_index, completed_steps_in_epoch, steps_per_epoch), "train_losses": [], "val_losses": []},
        optimizer_state={},
        cpu_rng_state=torch.get_rng_state(),
        cuda_rng_state=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    )
