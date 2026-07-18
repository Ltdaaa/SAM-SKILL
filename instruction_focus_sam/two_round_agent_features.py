from __future__ import annotations

from typing import Iterable

import numpy as np
from PIL import Image

from .focus import component_bbox, connected_components, normalize_response
from .prompt_skills import Prompt, expand_box


def build_round2_state_features(
    *,
    focus_map: np.ndarray,
    round1_mask: np.ndarray,
    high_threshold: float = 0.5,
    low_threshold: float = 0.25,
) -> dict[str, float]:
    focus = _resize_focus_to_mask(focus_map, round1_mask.shape[:2])
    mask = np.asarray(round1_mask, dtype=bool)
    image_area = max(mask.shape[0] * mask.shape[1], 1)
    mask_area = int(np.count_nonzero(mask))
    high_focus = focus >= float(high_threshold)
    low_focus = focus <= float(low_threshold)
    focus_total = float(np.sum(focus))
    inside_focus_sum = float(np.sum(focus[mask])) if mask.any() else 0.0
    outside_focus_sum = float(np.sum(focus[~mask])) if (~mask).any() else 0.0
    high_focus_total = int(np.count_nonzero(high_focus))
    high_focus_outside = int(np.count_nonzero(np.logical_and(high_focus, np.logical_not(mask))))
    low_focus_inside = int(np.count_nonzero(np.logical_and(low_focus, mask)))
    components = connected_components(mask)
    bbox = component_bbox(max(components, key=len)) if components else None
    bbox_aspect = 0.0
    if bbox is not None:
        y1, x1, y2, x2 = bbox
        bbox_w = max(1.0, float(x2 - x1 + 1))
        bbox_h = max(1.0, float(y2 - y1 + 1))
        bbox_aspect = bbox_w / bbox_h
    focus_mask_iou = _binary_iou(high_focus, mask)
    peak_inside = 0.0
    if focus.size:
        peak_y, peak_x = np.unravel_index(int(np.argmax(focus)), focus.shape)
        peak_inside = 1.0 if mask[peak_y, peak_x] else 0.0
    return {
        "round1_mask_area_ratio": float(mask_area / image_area),
        "round1_mask_component_count": float(len(components)),
        "round1_mask_bbox_aspect_ratio": float(bbox_aspect),
        "round1_focus_inside_mean": float(np.mean(focus[mask])) if mask.any() else 0.0,
        "round1_focus_outside_mean": float(np.mean(focus[~mask])) if (~mask).any() else 0.0,
        "round1_focus_inside_mass_ratio": float(inside_focus_sum / max(focus_total, 1e-6)),
        "round1_focus_outside_mass_ratio": float(outside_focus_sum / max(focus_total, 1e-6)),
        "round1_focus_peak_inside": float(peak_inside),
        "round1_high_focus_outside_ratio": float(high_focus_outside / max(high_focus_total, 1)),
        "round1_low_focus_inside_ratio": float(low_focus_inside / max(mask_area, 1)),
        "round1_focus_mask_iou": float(focus_mask_iou),
    }


def build_round2_correction_prompt_from_state(
    *,
    action: str,
    focus_map: np.ndarray,
    round1_mask: np.ndarray,
    image_shape: tuple[int, int],
    base_prompt: Prompt,
) -> Prompt:
    focus = _resize_focus_to_mask(focus_map, round1_mask.shape[:2])
    mask = np.asarray(round1_mask, dtype=bool)
    high_focus = focus >= 0.5
    if action == "keep":
        return Prompt(kind=base_prompt.kind, point=base_prompt.point, points=base_prompt.points, negative_points=base_prompt.negative_points, box=base_prompt.box)
    if action == "add_pos_point":
        candidate = np.logical_and(high_focus, np.logical_not(mask))
        point = _representative_points(candidate, max_points=1, image_shape=image_shape)
        if not point:
            point = _representative_points(high_focus, max_points=1, image_shape=image_shape)
        return Prompt(kind="point", point=point[0] if point else _image_center(image_shape))
    if action == "add_pos_points":
        candidate = np.logical_and(high_focus, np.logical_not(mask))
        points = _representative_points(candidate, max_points=2, image_shape=image_shape)
        if not points:
            points = _representative_points(high_focus, max_points=2, image_shape=image_shape)
        return Prompt(kind="point", points=tuple(points) if points else (_image_center(image_shape),))
    if action == "add_neg_point":
        candidate = np.logical_and(mask, focus <= 0.25)
        point = _representative_points(candidate, max_points=1, image_shape=image_shape)
        if not point:
            point = _representative_points(mask, max_points=1, image_shape=image_shape)
        return Prompt(kind="point", negative_points=tuple(point[:1]))
    if action == "add_neg_points":
        candidate = np.logical_and(mask, focus <= 0.25)
        points = _representative_points(candidate, max_points=2, image_shape=image_shape)
        if not points:
            points = _representative_points(mask, max_points=2, image_shape=image_shape)
        return Prompt(kind="point", negative_points=tuple(points))
    if action == "add_pos_neg_points":
        positive_candidate = np.logical_and(high_focus, np.logical_not(mask))
        negative_candidate = np.logical_and(mask, focus <= 0.25)
        positive_points = _representative_points(positive_candidate, max_points=2, image_shape=image_shape)
        negative_points = _representative_points(negative_candidate, max_points=2, image_shape=image_shape)
        if not positive_points:
            positive_points = _representative_points(high_focus, max_points=2, image_shape=image_shape)
        if not negative_points:
            negative_points = _representative_points(mask, max_points=2, image_shape=image_shape)
        return Prompt(
            kind="point",
            points=tuple(positive_points) if positive_points else (_image_center(image_shape),),
            negative_points=tuple(negative_points),
        )
    if action in {"refine_box", "refine_point_box"}:
        candidate = high_focus if int(np.count_nonzero(high_focus)) > 0 else mask
        box = _representative_box(candidate, image_shape)
        if action == "refine_box":
            return Prompt(kind="box", box=box)
        pos = _representative_points(np.logical_and(high_focus, np.logical_not(mask)), max_points=1, image_shape=image_shape)
        point = pos[0] if pos else _image_center(image_shape)
        return Prompt(kind="point_box", point=point, box=box)
    raise ValueError(f"unsupported round2 action: {action}")


def _resize_focus_to_mask(focus_map: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    focus = normalize_response(np.asarray(focus_map, dtype=np.float32))
    target_h, target_w = image_shape[:2]
    image = Image.fromarray((focus * 255).astype(np.uint8))
    resized = image.resize((target_w, target_h), resample=Image.BILINEAR)
    return np.asarray(resized, dtype=np.float32) / 255.0


def _representative_points(mask: np.ndarray, *, max_points: int, image_shape: tuple[int, int]) -> list[tuple[float, float]]:
    arr = np.asarray(mask, dtype=bool)
    image_h, image_w = image_shape[:2]
    components = sorted(connected_components(arr), key=len, reverse=True)[:max_points]
    points: list[tuple[float, float]] = []
    for component in components:
        ys = np.asarray([item[0] for item in component], dtype=np.float32)
        xs = np.asarray([item[1] for item in component], dtype=np.float32)
        if ys.size == 0:
            continue
        points.append(
            (
                min(max(float(xs.mean()), 0.0), max(float(image_w - 1), 0.0)),
                min(max(float(ys.mean()), 0.0), max(float(image_h - 1), 0.0)),
            )
        )
    return points


def _representative_box(mask: np.ndarray, image_shape: tuple[int, int]) -> tuple[float, float, float, float]:
    arr = np.asarray(mask, dtype=bool)
    image_h, image_w = image_shape[:2]
    components = sorted(connected_components(arr), key=len, reverse=True)
    if not components:
        return (0.0, 0.0, float(image_w), float(image_h))
    bbox = component_bbox(components[0])
    if bbox is None:
        return (0.0, 0.0, float(image_w), float(image_h))
    y1, x1, y2, x2 = bbox
    raw = (float(x1), float(y1), float(x2 + 1), float(y2 + 1))
    return expand_box(raw, image_w=image_w, image_h=image_h, ratio=0.05)


def _binary_iou(a: np.ndarray, b: np.ndarray) -> float:
    left = np.asarray(a, dtype=bool)
    right = np.asarray(b, dtype=bool)
    union = int(np.count_nonzero(np.logical_or(left, right)))
    if union == 0:
        return 1.0
    inter = int(np.count_nonzero(np.logical_and(left, right)))
    return float(inter / union)


def _image_center(image_shape: tuple[int, int]) -> tuple[float, float]:
    image_h, image_w = image_shape[:2]
    return (float(max(image_w - 1, 0)) / 2.0, float(max(image_h - 1, 0)) / 2.0)
