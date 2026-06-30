from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .alignment import LinearTextProjector


def resize_mask_to_feature_grid(mask: np.ndarray, grid_shape: tuple[int, int]) -> np.ndarray:
    arr = np.asarray(mask, dtype=np.float32)
    if arr.max(initial=0.0) <= 1.0:
        arr = arr * 255.0
    image = Image.fromarray(arr.astype(np.uint8), mode="L")
    resized = image.resize((grid_shape[1], grid_shape[0]), resample=Image.Resampling.BOX)
    return (np.asarray(resized, dtype=np.float32) / 255.0).clip(0.0, 1.0)


def fit_foreground_background_direction(
    dense_features: list[np.ndarray],
    mask_targets: list[np.ndarray],
    eps: float = 1e-8,
) -> np.ndarray:
    if len(dense_features) != len(mask_targets):
        raise ValueError("dense_features and mask_targets must have the same length")
    fg_sum: np.ndarray | None = None
    bg_sum: np.ndarray | None = None
    fg_weight = 0.0
    bg_weight = 0.0
    for dense, target in zip(dense_features, mask_targets):
        dense_arr = _normalize_rows(np.asarray(dense, dtype=np.float32).reshape(-1, dense.shape[-1]))
        target_arr = np.asarray(target, dtype=np.float32).reshape(-1, 1).clip(0.0, 1.0)
        bg_target = 1.0 - target_arr
        fg_sum = _accumulate(fg_sum, np.sum(dense_arr * target_arr, axis=0))
        bg_sum = _accumulate(bg_sum, np.sum(dense_arr * bg_target, axis=0))
        fg_weight += float(np.sum(target_arr))
        bg_weight += float(np.sum(bg_target))
    if fg_sum is None or bg_sum is None or fg_weight <= eps or bg_weight <= eps:
        raise ValueError("cannot fit alignment direction without foreground and background pixels")
    direction = (fg_sum / max(fg_weight, eps)) - (bg_sum / max(bg_weight, eps))
    return _normalize(direction)


def projector_from_target_vector(text_embedding: np.ndarray, target_vector: np.ndarray) -> LinearTextProjector:
    text = np.asarray(text_embedding, dtype=np.float32)
    target = _normalize(np.asarray(target_vector, dtype=np.float32))
    denom = float(np.dot(text, text))
    if denom <= 1e-8:
        raise ValueError("text_embedding must not be zero")
    weight = np.outer(target, text / denom).astype(np.float32)
    bias = np.zeros((target.shape[0],), dtype=np.float32)
    return LinearTextProjector(input_dim=text.shape[0], output_dim=target.shape[0], weight=weight, bias=bias)


def save_projector_npz(path: Path, projector: LinearTextProjector) -> None:
    if projector.weight is None:
        raise ValueError("projector must have learned weight")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        input_dim=np.asarray(projector.input_dim, dtype=np.int32),
        output_dim=np.asarray(projector.output_dim, dtype=np.int32),
        weight=np.asarray(projector.weight, dtype=np.float32),
        bias=np.asarray(projector.bias if projector.bias is not None else np.zeros(projector.output_dim), dtype=np.float32),
    )


def load_projector_npz(path: Path) -> LinearTextProjector:
    payload = np.load(path)
    return LinearTextProjector(
        input_dim=int(payload["input_dim"]),
        output_dim=int(payload["output_dim"]),
        weight=np.asarray(payload["weight"], dtype=np.float32),
        bias=np.asarray(payload["bias"], dtype=np.float32),
    )


def soft_area_ratio_from_logits(
    logits: torch.Tensor,
    threshold: float = 0.5,
    temperature: float = 0.1,
) -> torch.Tensor:
    focus = _normalized_focus_tensor(logits)
    activated = torch.sigmoid((focus - float(threshold)) / max(float(temperature), 1e-6))
    return activated.mean()


def compute_focus_loss(
    logits: torch.Tensor,
    target_mask: torch.Tensor,
    lambda_sparse: float = 0.01,
    lambda_area: float = 0.05,
    threshold: float = 0.5,
    temperature: float = 0.1,
    margin: float = 0.2,
) -> dict[str, torch.Tensor]:
    target = target_mask.float().clamp(0.0, 1.0)
    background = 1.0 - target
    fg_weight = target.sum().clamp_min(1e-6)
    bg_weight = background.sum().clamp_min(1e-6)

    fg_mean = (logits * target).sum() / fg_weight
    bg_mean = (logits * background).sum() / bg_weight
    align_loss = torch.relu(torch.as_tensor(float(margin), device=logits.device) - fg_mean + bg_mean)

    focus = _normalized_focus_tensor(logits)
    sparse_loss = focus.mean()
    pred_area_ratio = soft_area_ratio_from_logits(logits, threshold=threshold, temperature=temperature)
    target_area_ratio = target.mean()
    area_loss = F.mse_loss(pred_area_ratio, target_area_ratio)
    total_loss = align_loss + float(lambda_sparse) * sparse_loss + float(lambda_area) * area_loss
    return {
        "total_loss": total_loss,
        "align_loss": align_loss,
        "sparse_loss": sparse_loss,
        "area_loss": area_loss,
        "pred_area_ratio": pred_area_ratio,
    }


def optimize_target_vector(
    dense_features: list[np.ndarray],
    mask_targets: list[np.ndarray],
    epochs: int = 200,
    learning_rate: float = 0.05,
    lambda_sparse: float = 0.01,
    lambda_area: float = 0.05,
    threshold: float = 0.5,
    temperature: float = 0.1,
    margin: float = 0.2,
    device: str = "cpu",
) -> tuple[np.ndarray, dict[str, float]]:
    if len(dense_features) != len(mask_targets):
        raise ValueError("dense_features and mask_targets must have the same length")
    if not dense_features:
        raise ValueError("dense_features must not be empty")

    normalized_dense_maps = [_dense_feature_tensor(dense, device=device) for dense in dense_features]
    target_tensors = [
        torch.as_tensor(np.asarray(target, dtype=np.float32), dtype=torch.float32, device=device)
        for target in mask_targets
    ]
    init_vector = fit_foreground_background_direction(dense_features, mask_targets)
    parameter = torch.nn.Parameter(torch.as_tensor(init_vector, dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam([parameter], lr=float(learning_rate))

    final_terms: dict[str, float] = {}
    for _ in range(max(int(epochs), 1)):
        optimizer.zero_grad()
        total_loss = torch.zeros((), dtype=torch.float32, device=device)
        align_loss = torch.zeros((), dtype=torch.float32, device=device)
        sparse_loss = torch.zeros((), dtype=torch.float32, device=device)
        area_loss = torch.zeros((), dtype=torch.float32, device=device)
        pred_area_ratio = torch.zeros((), dtype=torch.float32, device=device)
        normalized_vector = F.normalize(parameter, dim=0)
        for dense_tensor, target_tensor in zip(normalized_dense_maps, target_tensors):
            logits = torch.tensordot(dense_tensor, normalized_vector, dims=([-1], [0]))
            terms = compute_focus_loss(
                logits,
                target_tensor,
                lambda_sparse=lambda_sparse,
                lambda_area=lambda_area,
                threshold=threshold,
                temperature=temperature,
                margin=margin,
            )
            total_loss = total_loss + terms["total_loss"]
            align_loss = align_loss + terms["align_loss"]
            sparse_loss = sparse_loss + terms["sparse_loss"]
            area_loss = area_loss + terms["area_loss"]
            pred_area_ratio = pred_area_ratio + terms["pred_area_ratio"]

        sample_count = float(len(normalized_dense_maps))
        loss = total_loss / sample_count
        loss.backward()
        optimizer.step()
        final_terms = {
            "final_total_loss": float((total_loss / sample_count).detach().cpu().item()),
            "final_align_loss": float((align_loss / sample_count).detach().cpu().item()),
            "final_sparse_loss": float((sparse_loss / sample_count).detach().cpu().item()),
            "final_area_loss": float((area_loss / sample_count).detach().cpu().item()),
            "final_pred_area_ratio": float((pred_area_ratio / sample_count).detach().cpu().item()),
        }

    learned = F.normalize(parameter.detach(), dim=0).cpu().numpy().astype(np.float32)
    summary = {
        "epochs": float(max(int(epochs), 1)),
        "learning_rate": float(learning_rate),
        "lambda_sparse": float(lambda_sparse),
        "lambda_area": float(lambda_area),
        "threshold": float(threshold),
        "temperature": float(temperature),
        "margin": float(margin),
        **final_terms,
    }
    return learned, summary


def _accumulate(current: np.ndarray | None, value: np.ndarray) -> np.ndarray:
    return value.astype(np.float32) if current is None else current + value.astype(np.float32)


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, norms, out=np.zeros_like(matrix), where=norms > 1e-8)


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-8:
        return np.zeros_like(vector, dtype=np.float32)
    return (vector / norm).astype(np.float32)


def _dense_feature_tensor(dense: np.ndarray, device: str) -> torch.Tensor:
    dense_tensor = torch.as_tensor(np.asarray(dense, dtype=np.float32), dtype=torch.float32, device=device)
    return F.normalize(dense_tensor, dim=-1)


def _normalized_focus_tensor(logits: torch.Tensor) -> torch.Tensor:
    low = torch.min(logits)
    high = torch.max(logits)
    scale = (high - low).clamp_min(1e-6)
    return ((logits - low) / scale).clamp(0.0, 1.0)
