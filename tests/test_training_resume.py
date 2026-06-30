from __future__ import annotations

from pathlib import Path

import torch

from instruction_focus_sam.training_resume import (
    ResumeState,
    build_adapter_only_resume_state,
    build_epoch_batches,
    compute_train_steps,
    load_resume_state,
    save_resume_state,
    trim_completed_batches,
)


def test_build_epoch_batches_is_deterministic_per_epoch() -> None:
    batches_a = build_epoch_batches(10, 3, seed=7, epoch_index=0)
    batches_b = build_epoch_batches(10, 3, seed=7, epoch_index=0)
    batches_c = build_epoch_batches(10, 3, seed=7, epoch_index=1)

    assert batches_a == batches_b
    assert batches_a != batches_c
    assert sum(len(batch) for batch in batches_a) == 10


def test_trim_completed_batches_skips_exact_number_of_steps() -> None:
    batches = [[0], [1], [2], [3], [4]]

    assert trim_completed_batches(batches, 0) == batches
    assert trim_completed_batches(batches, 2) == [[2], [3], [4]]
    assert trim_completed_batches(batches, 5) == []


def test_save_and_load_resume_state_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "resume_state.pt"
    state = ResumeState(
        epoch_index=1,
        completed_steps_in_epoch=23,
        train_steps=8023,
        metrics={"train_losses": [0.1, 0.2], "val_losses": [0.3]},
        optimizer_state={"state": {}, "param_groups": [{"lr": 2e-4}]},
        cpu_rng_state=torch.get_rng_state(),
        cuda_rng_state=None,
    )

    save_resume_state(path, state)
    loaded = load_resume_state(path)

    assert loaded.epoch_index == 1
    assert loaded.completed_steps_in_epoch == 23
    assert loaded.train_steps == 8023
    assert loaded.metrics["train_losses"] == [0.1, 0.2]
    assert loaded.optimizer_state["param_groups"][0]["lr"] == 2e-4
    assert torch.equal(loaded.cpu_rng_state, state.cpu_rng_state)


def test_save_resume_state_can_overwrite_and_remain_loadable(tmp_path: Path) -> None:
    path = tmp_path / "resume_state.pt"
    first = ResumeState(
        epoch_index=0,
        completed_steps_in_epoch=8,
        train_steps=8,
        metrics={"train_losses": [1.0], "val_losses": []},
        optimizer_state={"state": {}, "param_groups": [{"lr": 2e-4}]},
        cpu_rng_state=torch.get_rng_state(),
        cuda_rng_state=None,
    )
    second = ResumeState(
        epoch_index=1,
        completed_steps_in_epoch=24,
        train_steps=8024,
        metrics={"train_losses": [0.5], "val_losses": [0.2]},
        optimizer_state={"state": {}, "param_groups": [{"lr": 1e-4}]},
        cpu_rng_state=torch.get_rng_state(),
        cuda_rng_state=None,
    )

    save_resume_state(path, first)
    save_resume_state(path, second)
    loaded = load_resume_state(path)

    assert loaded.epoch_index == 1
    assert loaded.completed_steps_in_epoch == 24
    assert loaded.train_steps == 8024
    assert loaded.optimizer_state["param_groups"][0]["lr"] == 1e-4


def test_build_adapter_only_resume_state_recovers_position_without_optimizer() -> None:
    resumed = build_adapter_only_resume_state(
        epoch_index=1,
        completed_steps_in_epoch=2850,
        steps_per_epoch=8000,
    )

    assert resumed.epoch_index == 1
    assert resumed.completed_steps_in_epoch == 2850
    assert resumed.train_steps == compute_train_steps(1, 2850, 8000)
    assert resumed.optimizer_state == {}
    assert resumed.metrics["val_losses"] == []
