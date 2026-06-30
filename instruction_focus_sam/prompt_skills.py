from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .focus import component_bbox, largest_component


Point = Tuple[float, float]
Box = Tuple[float, float, float, float]


@dataclass(frozen=True)
class Prompt:
    kind: str
    point: Point | None = None
    points: Tuple[Point, ...] | None = None
    negative_points: Tuple[Point, ...] | None = None
    box: Box | None = None


@dataclass(frozen=True)
class PointSkill:
    threshold: float = 0.5

    def build(self, focus_map: np.ndarray, image_shape: Tuple[int, int]) -> Prompt:
        point = component_centroid_point(focus_map, image_shape, threshold=self.threshold)
        return Prompt(kind="point", point=point)


@dataclass(frozen=True)
class BoxSkill:
    threshold: float = 0.5
    expand_ratio: float = 0.1

    def build(self, focus_map: np.ndarray, image_shape: Tuple[int, int]) -> Prompt:
        box = component_box(focus_map, image_shape, threshold=self.threshold, expand_ratio=self.expand_ratio)
        return Prompt(kind="box", box=box)


@dataclass(frozen=True)
class PointBoxSkill:
    threshold: float = 0.5
    expand_ratio: float = 0.1

    def build(self, focus_map: np.ndarray, image_shape: Tuple[int, int]) -> Prompt:
        point = component_centroid_point(focus_map, image_shape, threshold=self.threshold)
        box = component_box(focus_map, image_shape, threshold=self.threshold, expand_ratio=self.expand_ratio)
        return Prompt(kind="point_box", point=point, box=box)


def build_prompt(action: str, focus_map: np.ndarray, image_shape: Tuple[int, int]) -> Prompt:
    if action == "point":
        return PointSkill().build(focus_map, image_shape)
    if action == "box":
        return BoxSkill().build(focus_map, image_shape)
    if action == "point_box":
        return PointBoxSkill().build(focus_map, image_shape)
    raise ValueError(f"unknown prompt action: {action}")


def component_centroid_point(focus_map: np.ndarray, image_shape: Tuple[int, int], threshold: float = 0.5) -> Point:
    component = largest_component(focus_map, threshold=threshold)
    height, width = np.asarray(focus_map).shape[:2]
    image_h, image_w = image_shape[:2]
    if not component:
        y, x = np.unravel_index(int(np.argmax(focus_map)), np.asarray(focus_map).shape)
        return _map_cell_center_to_image(y, x, height, width, image_h, image_w)
    ys = np.asarray([item[0] for item in component], dtype=np.float32)
    xs = np.asarray([item[1] for item in component], dtype=np.float32)
    return _map_cell_center_to_image(float(np.mean(ys)), float(np.mean(xs)), height, width, image_h, image_w)


def component_box(
    focus_map: np.ndarray,
    image_shape: Tuple[int, int],
    threshold: float = 0.5,
    expand_ratio: float = 0.1,
) -> Box:
    arr = np.asarray(focus_map)
    height, width = arr.shape[:2]
    image_h, image_w = image_shape[:2]
    component = largest_component(arr, threshold=threshold)
    bbox = component_bbox(component)
    if bbox is None:
        y, x = np.unravel_index(int(np.argmax(arr)), arr.shape)
        bbox = (y, x, y, x)
    y1, x1, y2, x2 = bbox
    scale_x = float(image_w) / max(width, 1)
    scale_y = float(image_h) / max(height, 1)
    raw = (x1 * scale_x, y1 * scale_y, (x2 + 1) * scale_x, (y2 + 1) * scale_y)
    return expand_box(raw, image_w=image_w, image_h=image_h, ratio=expand_ratio)


def expand_box(box: Box, image_w: int, image_h: int, ratio: float) -> Box:
    x1, y1, x2, y2 = box
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)
    dx = box_w * float(ratio)
    dy = box_h * float(ratio)
    return (
        max(0.0, x1 - dx),
        max(0.0, y1 - dy),
        min(float(image_w), x2 + dx),
        min(float(image_h), y2 + dy),
    )


def _map_cell_center_to_image(
    y: float,
    x: float,
    map_h: int,
    map_w: int,
    image_h: int,
    image_w: int,
) -> Point:
    scale_x = float(image_w) / max(map_w, 1)
    scale_y = float(image_h) / max(map_h, 1)
    return ((float(x) + 0.5) * scale_x, (float(y) + 0.5) * scale_y)
