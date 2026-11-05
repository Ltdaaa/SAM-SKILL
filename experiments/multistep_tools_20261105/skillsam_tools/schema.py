"""Machine-readable function parameters for a future external policy/teacher."""
from copy import deepcopy

from .contracts import TOOL_FIELDS


def tool_schema():
    coordinate = {"type": "string", "enum": ["pixel", "normalized"]}
    ident = {"type": "string", "minLength": 1, "maxLength": 128}
    point = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
    points = {"type": "array", "items": point}
    box = {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}
    ids = {"type": "array", "items": ident, "uniqueItems": True}
    replacement = {"type": "object", "required": ["old_id", "new_id"], "additionalProperties": False,
                   "properties": {"old_id": ident, "new_id": ident}}
    properties = {
        "locate": {"region": box, "coordinate_space": coordinate},
        "segment_box": {"box_id": ident, "box": box, "coordinate_space": coordinate},
        "segment_point": {"positive_points": dict(points, minItems=1), "coordinate_space": coordinate},
        "segment_box_point": {"box_id": ident, "box": box, "positive_points": dict(points, minItems=1),
                              "coordinate_space": coordinate},
        "refine": {"mask_id": ident, "positive_points": points, "negative_points": points,
                   "coordinate_space": coordinate},
        "update_masks": {"add": ids, "remove": ids, "replace": {"type": "array", "items": replacement}},
        "stop": {},
    }
    descriptions = {
        "locate": "Locate the fixed text target in the full image or ROI; return proposal IDs in full-image pixels.",
        "segment_box": "Run frozen SAM with exactly one proposal ID or explicit XYXY box; create an inactive mask.",
        "segment_point": "Run frozen SAM with positive points; create an inactive mask.",
        "segment_box_point": "Run frozen SAM with a box and positive points; create an inactive mask.",
        "refine": "Append positive/background-negative points to a mask's prompt history and low-res prior; create a new inactive version.",
        "update_masks": "Atomically add/remove/replace active mask IDs; rebuild their union without pixel subtraction.",
        "stop": "Retain the current union and end the session, including a valid empty union.",
    }
    tools = []
    for name, (required, _) in TOOL_FIELDS.items():
        params = dict(type="object", properties=deepcopy(properties[name]), required=list(required),
                      additionalProperties=False)
        if name in ("segment_box", "segment_box_point"):
            params["oneOf"] = [dict(required=["box_id"], **{"not": {"required": ["box"]}}),
                               dict(required=["box", "coordinate_space"], **{"not": {"required": ["box_id"]}})]
            if name == "segment_box":
                params["oneOf"][0]["not"] = {"anyOf": [{"required": ["box"]}, {"required": ["coordinate_space"]}]}
        if name == "locate":
            params["dependentRequired"] = {"region": ["coordinate_space"], "coordinate_space": ["region"]}
        if name == "refine":
            params["anyOf"] = [{"required": [field], "properties": {field: dict(points, minItems=1)}}
                               for field in ("positive_points", "negative_points")]
        if name == "update_masks":
            params["anyOf"] = [{"required": [field], "properties": {field: dict(properties[name][field], minItems=1)}}
                               for field in ("add", "remove", "replace")]
        tools.append(dict(name=name, description=descriptions[name], parameters=params))
    return dict(schema="skillsam_tools_v1", json_schema_dialect="https://json-schema.org/draft/2020-12/schema",
                action_envelope={"tool": "one of tools[].name", "arguments": "matching parameters"},
                state_validation_required=True, tools=tools)
