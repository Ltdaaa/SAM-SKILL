from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .prompt_skills import Prompt


def save_probe_visualization(
    image: np.ndarray,
    focus_map: np.ndarray,
    prompt: Prompt,
    predicted_mask: np.ndarray,
    gt_mask: np.ndarray | None,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4 if gt_mask is not None else 3, figsize=(16, 4))
    axes = np.asarray(axes).reshape(-1)

    axes[0].imshow(image)
    _draw_prompt(axes[0], prompt)
    axes[0].set_title("image + prompt")

    axes[1].imshow(image)
    axes[1].imshow(focus_map, cmap="jet", alpha=0.45, extent=(0, image.shape[1], image.shape[0], 0))
    axes[1].set_title("focus map")

    axes[2].imshow(_mask_overlay(image, predicted_mask, color=(0, 255, 80)))
    axes[2].set_title("SAM mask")

    if gt_mask is not None:
        axes[3].imshow(_mask_overlay(image, gt_mask, color=(255, 80, 0)))
        axes[3].set_title("GT mask")

    for axis in axes:
        axis.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02, wspace=0.05)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _draw_prompt(axis, prompt: Prompt) -> None:
    if prompt.box is not None:
        x1, y1, x2, y2 = prompt.box
        rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color="yellow", linewidth=2)
        axis.add_patch(rect)
    points = list(prompt.points or ())
    if prompt.point is not None:
        points.append(prompt.point)
    if points:
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        axis.scatter(xs, ys, c="cyan", s=60, marker="x", linewidths=2)


def _mask_overlay(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    base = np.asarray(image, dtype=np.float32).copy()
    mask_arr = np.asarray(mask, dtype=bool)
    overlay = np.asarray(color, dtype=np.float32)
    base[mask_arr] = base[mask_arr] * 0.45 + overlay * 0.55
    return np.clip(base, 0, 255).astype(np.uint8)
