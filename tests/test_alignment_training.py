from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from instruction_focus_sam.alignment_training import (
    compute_focus_loss,
    fit_foreground_background_direction,
    load_projector_npz,
    optimize_target_vector,
    projector_from_target_vector,
    resize_mask_to_feature_grid,
    save_projector_npz,
    soft_area_ratio_from_logits,
)


def test_resize_mask_to_feature_grid_returns_soft_targets() -> None:
    mask = np.zeros((4, 4), dtype=bool)
    mask[:2, :2] = True

    target = resize_mask_to_feature_grid(mask, grid_shape=(2, 2))

    assert target.shape == (2, 2)
    assert target[0, 0] > 0.9
    assert target[1, 1] < 0.1


def test_fit_foreground_background_direction_points_to_foreground_feature() -> None:
    dense = np.zeros((2, 2, 3), dtype=np.float32)
    dense[0, 0] = np.asarray([2.0, 0.0, 0.0], dtype=np.float32)
    dense[1, 1] = np.asarray([0.0, 2.0, 0.0], dtype=np.float32)
    target = np.zeros((2, 2), dtype=np.float32)
    target[0, 0] = 1.0

    direction = fit_foreground_background_direction([dense], [target])

    assert direction.shape == (3,)
    assert np.linalg.norm(direction) == pytest.approx(1.0)
    assert direction[0] > direction[1]


def test_projector_from_target_vector_reconstructs_target_direction() -> None:
    text = np.asarray([3.0, 4.0], dtype=np.float32)
    target = np.asarray([0.0, 2.0, 0.0], dtype=np.float32)

    projector = projector_from_target_vector(text, target)
    projected = projector.project(text)

    assert projected.shape == (3,)
    assert projected.tolist() == pytest.approx([0.0, 1.0, 0.0])


def test_save_and_load_projector_npz_round_trips(tmp_path: Path) -> None:
    text = np.asarray([1.0, 0.0], dtype=np.float32)
    target = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
    projector = projector_from_target_vector(text, target)
    path = tmp_path / "projector.npz"

    save_projector_npz(path, projector)
    loaded = load_projector_npz(path)

    assert loaded.project(text).tolist() == pytest.approx([0.0, 1.0, 0.0])


def test_soft_area_ratio_from_logits_tracks_activated_fraction() -> None:
    logits = torch.tensor([[3.0, 3.0], [-3.0, -3.0]], dtype=torch.float32)

    area_ratio = soft_area_ratio_from_logits(logits, threshold=0.5, temperature=0.1)

    assert float(area_ratio) == pytest.approx(0.5, abs=0.05)


def test_compute_focus_loss_reports_sparse_and_area_terms() -> None:
    logits = torch.tensor([[4.0, -4.0], [4.0, -4.0]], dtype=torch.float32)
    target = torch.tensor([[1.0, 0.0], [1.0, 0.0]], dtype=torch.float32)

    losses = compute_focus_loss(
        logits,
        target,
        lambda_sparse=0.05,
        lambda_area=0.1,
        threshold=0.5,
        temperature=0.1,
        margin=0.2,
    )

    assert set(losses) == {
        "total_loss",
        "align_loss",
        "sparse_loss",
        "area_loss",
        "pred_area_ratio",
    }
    assert float(losses["align_loss"]) >= 0.0
    assert float(losses["sparse_loss"]) > 0.0
    assert float(losses["area_loss"]) < 0.01
    assert float(losses["pred_area_ratio"]) == pytest.approx(0.5, abs=0.05)


def test_optimize_target_vector_learns_foreground_favoring_direction() -> None:
    dense = np.zeros((2, 2, 3), dtype=np.float32)
    dense[0, 0] = np.asarray([3.0, 0.0, 0.0], dtype=np.float32)
    dense[0, 1] = np.asarray([0.0, 3.0, 0.0], dtype=np.float32)
    dense[1, 0] = np.asarray([0.0, 2.0, 0.0], dtype=np.float32)
    dense[1, 1] = np.asarray([0.0, 1.0, 1.0], dtype=np.float32)
    target = np.zeros((2, 2), dtype=np.float32)
    target[0, 0] = 1.0

    direction, summary = optimize_target_vector(
        [dense],
        [target],
        epochs=120,
        learning_rate=0.1,
        lambda_sparse=0.01,
        lambda_area=0.05,
        threshold=0.5,
        temperature=0.2,
        margin=0.2,
        device="cpu",
    )

    assert direction.shape == (3,)
    assert np.linalg.norm(direction) == pytest.approx(1.0, abs=1e-4)
    assert direction[0] > direction[1]
    assert summary["final_total_loss"] >= 0.0
