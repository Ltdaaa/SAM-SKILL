"""Strict JSON actions and full-resolution coordinate conventions."""
from dataclasses import dataclass
import json
import math

import numpy as np


class ToolError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ToolError(message)


def keys(value, required=(), optional=()):
    require(type(value) is dict, "Expected an object")
    require(set(required) <= set(value) <= set(required) | set(optional),
            f"Invalid fields; required={list(required)}, optional={list(optional)}")


def identifier(value):
    require(type(value) is str and bool(value) and len(value) <= 128,
            "Invalid ID")
    return value


def number(value):
    require(type(value) in (int, float) and math.isfinite(value), "Expected a finite number")
    return float(value)


def vector(value, length):
    require(type(value) in (list, tuple) and len(value) == length, "Invalid coordinate shape")
    return tuple(number(v) for v in value)


def box_pixels(value, space, shape):
    h, w = shape
    box = np.array(vector(value, 4), dtype=float)
    require(space in ("pixel", "normalized"), "Unknown coordinate space")
    if space == "normalized":
        require(((box >= 0) & (box <= 1)).all(), "Normalized box outside [0,1]")
        box *= [w, h, w, h]
    x1, y1, x2, y2 = box
    require(0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h,
            "Box must be non-degenerate XYXY within image edges")
    return tuple(box.tolist())


def point_pixels(values, space, shape):
    require(type(values) is list, "Points must be a list")
    h, w = shape
    require(space in ("pixel", "normalized"), "Unknown coordinate space")
    result = []
    for value in values:
        x, y = vector(value, 2)
        if space == "normalized":
            require(0 <= x <= 1 and 0 <= y <= 1, "Normalized point outside [0,1]")
            x, y = x * (w - 1), y * (h - 1)
        require(0 <= x <= w - 1 and 0 <= y <= h - 1, "Point outside pixel centers")
        result.append((x, y))
    return tuple(result)


TOOL_FIELDS = {
    "locate": ((), ("region", "coordinate_space")),
    "segment_box": ((), ("box_id", "box", "coordinate_space")),
    "segment_point": (("positive_points", "coordinate_space"), ()),
    "segment_box_point": (("positive_points", "coordinate_space"), ("box_id", "box")),
    "refine": (("mask_id", "coordinate_space"), ("positive_points", "negative_points")),
    "update_masks": ((), ("add", "remove", "replace")),
    "stop": ((), ()),
}


@dataclass(frozen=True)
class Action:
    tool: str
    arguments: dict

    @classmethod
    def parse(cls, value):
        keys(value, ("tool", "arguments"))
        require(type(value["tool"]) is str and value["tool"] in TOOL_FIELDS, "Unknown tool")
        required, optional = TOOL_FIELDS[value["tool"]]
        keys(value["arguments"], required, optional)
        try:
            copied = json.loads(json.dumps(value, allow_nan=False))
        except (TypeError, ValueError) as error:
            raise ToolError("Action must contain only finite JSON values") from error
        return cls(copied["tool"], copied["arguments"])

    def as_dict(self):
        return {"tool": self.tool, "arguments": self.arguments}


@dataclass(frozen=True)
class Budgets:
    max_steps: int = 32
    max_sam_calls: int = 16
    max_locator_calls: int = 4
    max_proposals_per_call: int = 16
    max_masks: int = 16
    max_points_per_prompt: int = 32
    require_initial_locate: bool = True

    def __post_init__(self):
        for key, value in vars(self).items():
            if key == "require_initial_locate":
                require(type(value) is bool, "require_initial_locate must be boolean")
            else:
                require(type(value) is int and value > 0, f"Invalid budget: {key}")
