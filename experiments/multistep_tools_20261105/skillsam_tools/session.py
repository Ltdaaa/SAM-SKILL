"""Bounded state machine. Runtime observations contain no GT or oracle scores."""
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import time

import numpy as np

from .backends import checked_detections, image_digest
from .contracts import (Action, Budgets, TOOL_FIELDS, ToolError, box_pixels,
                        identifier, keys, point_pixels, require)


@dataclass(frozen=True)
class MaskVersion:
    mask: np.ndarray
    low_res_logits: np.ndarray
    box: tuple | None
    points: tuple
    labels: tuple
    score: float
    parent_id: str | None
    sam_output_index: int


class ToolSession:
    def __init__(self, image, target, predictor, locator, query_id="query", budgets=None):
        require(isinstance(image, np.ndarray) and image.dtype == np.uint8 and
                image.ndim == 3 and image.shape[2] == 3 and min(image.shape[:2]) > 0,
                "Expected a nonempty RGB uint8 image")
        require(type(target) is str and bool(target.strip()) and len(target) <= 4096,
                "Nonempty target text required")
        self.query_id, self.target = identifier(query_id), target
        self.budgets = Budgets() if budgets is None else budgets
        require(isinstance(self.budgets, Budgets), "Invalid budgets")
        self.image = image.copy()
        self.image.setflags(write=False)
        self.shape = self.image.shape[:2]
        self.image_sha256 = image_digest(self.image)
        self.predictor, self.locator = predictor, locator
        self._boxes, self._masks, self._active, self._trace = {}, {}, (), []
        self._located, self._encoder_ready = False, False
        self.termination_reason = None
        self.counts = dict(actions_attempted=0, locator_calls=0, sam_image_encoder_calls=0,
                           sam_decoder_calls=0, sam_outputs_created=0)

    @property
    def closed(self):
        return self.termination_reason is not None

    @property
    def trace(self):
        return deepcopy(self._trace)

    def current_mask(self):
        output = np.zeros(self.shape, bool)
        for mid in self._active:
            output |= self._masks[mid].mask
        return output

    def get_mask(self, mask_id):
        require(mask_id in self._masks, "Unknown mask ID")
        return self._masks[mask_id].mask.copy()

    def available_tools(self):
        if self.closed:
            return []
        if self.budgets.require_initial_locate and not self._located:
            return ["locate"] if self.counts["locator_calls"] < self.budgets.max_locator_calls else []
        result = list(TOOL_FIELDS)
        if self.counts["locator_calls"] >= self.budgets.max_locator_calls:
            result.remove("locate")
        if (self.counts["sam_decoder_calls"] >= self.budgets.max_sam_calls or
                len(self._masks) >= self.budgets.max_masks):
            for tool in ("segment_box", "segment_point", "segment_box_point", "refine"):
                result.remove(tool)
        elif not self._masks:
            result.remove("refine")
        return result

    def observe(self):
        output = self.current_mask()
        return dict(
            schema="skillsam_observation_v1", query_id=self.query_id, target=self.target,
            image=dict(artifact="image.png", shape=list(self.shape), rgb_sha256=self.image_sha256),
            step=self.counts["actions_attempted"], available_tools=self.available_tools(),
            proposals=[dict(id=bid, box=list(row[0]), detector_score=row[1],
                            locate_step=row[2]) for bid, row in self._boxes.items()],
            masks=[dict(id=mid, artifact=f"masks/{mid}.npz", pixels=int(row.mask.sum()),
                        mask_sha256=hashlib.sha256(row.mask.tobytes()).hexdigest(),
                        sam_score=row.score, sam_output_index=row.sam_output_index,
                        parent_id=row.parent_id, active=mid in self._active,
                        prompt=dict(box=None if row.box is None else list(row.box),
                                    points=[list(p) for p in row.points], labels=list(row.labels),
                                    coordinate_space="pixel")) for mid, row in self._masks.items()],
            active_ids=list(self._active), output_pixels=int(output.sum()),
            output_sha256=hashlib.sha256(output.tobytes()).hexdigest(),
            counts=dict(self.counts), budgets=asdict(self.budgets),
            termination_reason=self.termination_reason)

    def execute(self, raw_action):
        require(not self.closed, "Session is closed")
        before = self.observe()
        self.counts["actions_attempted"] += 1
        started = time.perf_counter()
        action, failure, result = None, None, None
        try:
            action = Action.parse(raw_action.as_dict() if isinstance(raw_action, Action) else raw_action)
            require(action.tool in before["available_tools"], "Tool unavailable in this state or budget")
            result = self._dispatch(action)
            status = "ok"
        except Exception as error:
            failure = error
            status = "rejected" if isinstance(error, ToolError) else "backend_error"
        if not self.closed and self.counts["actions_attempted"] >= self.budgets.max_steps:
            self.termination_reason = "step_budget_exhausted"
        if not self.closed and not self.available_tools():
            self.termination_reason = "no_available_tools"
        event = dict(step=self.counts["actions_attempted"], observation_before=before,
                     action=None if action is None else action.as_dict(),
                     rejected_action_repr=None if action is not None else repr(raw_action)[:2048],
                     status=status, result=result,
                     error=None if failure is None else dict(type=type(failure).__name__, message=str(failure)),
                     elapsed_unsynchronized_seconds=time.perf_counter() - started,
                     observation_after=self.observe())
        self._trace.append(deepcopy(event))
        if failure is not None:
            raise ToolError(f"Step {event['step']} {status}: {failure}") from failure
        return deepcopy(event)

    def finish(self, reason="script_exhausted"):
        """External truncation is explicitly NOT a policy stop action."""
        require(reason in ("script_exhausted", "execution_error", "external_budget"), "Unknown end reason")
        if not self.closed:
            self.termination_reason = reason

    def _dispatch(self, action):
        a, tool = action.arguments, action.tool
        if tool == "stop":
            self.termination_reason = "policy_stop"
            return dict(active_ids=list(self._active))
        if tool == "locate":
            return self._locate(a)
        if tool == "update_masks":
            return self._update(a)
        if tool == "refine":
            mid = identifier(a["mask_id"])
            require(mid in self._masks, "Unknown source mask")
            old = self._masks[mid]
            positive = point_pixels(a.get("positive_points", []), a["coordinate_space"], self.shape)
            negative = point_pixels(a.get("negative_points", []), a["coordinate_space"], self.shape)
            require(bool(positive or negative), "Refine needs at least one new point")
            points = old.points + positive + negative
            labels = old.labels + (1,) * len(positive) + (0,) * len(negative)
            return self._segment(old.box, points, labels, mid, old.low_res_logits)
        box = self._resolve_box(a) if tool in ("segment_box", "segment_box_point") else None
        points = () if tool == "segment_box" else point_pixels(
            a["positive_points"], a["coordinate_space"], self.shape)
        if tool != "segment_box":
            require(bool(points), "Initial point prompting needs a positive point")
        return self._segment(box, points, (1,) * len(points), None, None)

    def _resolve_box(self, a):
        require(("box_id" in a) != ("box" in a), "Provide exactly one of box_id or box")
        if "box_id" in a:
            bid = identifier(a["box_id"])
            require(bid in self._boxes, "Unknown proposal ID")
            if "positive_points" not in a:
                require("coordinate_space" not in a, "Proposal ID already uses pixel coordinates")
            return self._boxes[bid][0]
        require("coordinate_space" in a, "Raw boxes require an explicit coordinate_space")
        return box_pixels(a["box"], a["coordinate_space"], self.shape)

    def _locate(self, a):
        require(("region" in a) == ("coordinate_space" in a), "Region requires coordinate_space")
        region = None if "region" not in a else box_pixels(a["region"], a["coordinate_space"], self.shape)
        self.counts["locator_calls"] += 1
        boxes, scores = self.locator.locate(self.image.copy(), self.target, region=region)
        boxes, scores = checked_detections(boxes, scores, self.shape)
        ids, offset = [], len(self._boxes)
        for i, (box, score) in enumerate(zip(boxes[:self.budgets.max_proposals_per_call],
                                             scores[:self.budgets.max_proposals_per_call])):
            bid = f"b{offset + i:04d}"
            self._boxes[bid] = (tuple(box.tolist()), float(score), self.counts["actions_attempted"])
            ids.append(bid)
        self._located = True
        return dict(proposal_ids=ids, detector_proposals_returned=len(boxes), region=region,
                    locator_kind=getattr(self.locator, "info", {}).get("kind", "injected"))

    def _segment(self, box, points, labels, parent_id, prior):
        require(len(points) <= self.budgets.max_points_per_prompt, "Point budget exceeded")
        require(len(set(points)) == len(points), "Repeated or conflicting point coordinates")
        if not self._encoder_ready:
            self.counts["sam_image_encoder_calls"] += 1
            self.predictor.set_image(self.image.copy())
            self._encoder_ready = True
        self.counts["sam_decoder_calls"] += 1
        masks, scores, logits = self.predictor.predict(
            point_coords=None if not points else np.asarray(points, dtype=np.float32),
            point_labels=None if not points else np.asarray(labels, dtype=np.int32),
            box=None if box is None else np.asarray(box, dtype=np.float32),
            mask_input=None if prior is None else prior.copy(),
            multimask_output=True)
        masks, scores, logits = np.asarray(masks), np.asarray(scores, dtype=float), np.asarray(logits)
        require(masks.dtype == bool and masks.ndim == 3 and masks.shape[1:] == self.shape and
                len(masks) > 0, "SAM must return boolean C x H x W masks")
        require(scores.shape == (len(masks),) and np.isfinite(scores).all(), "Invalid SAM scores")
        require(logits.shape == (len(masks), 256, 256) and np.issubdtype(logits.dtype, np.floating)
                and np.isfinite(logits).all(), "SAM low-resolution logits must be finite C x 256 x 256")
        winner = int(np.argmax(scores))
        mask, low = masks[winner].copy(), logits[winner:winner + 1].astype(np.float32)
        require(np.isfinite(low).all(), "SAM logits overflowed float32")
        mask.setflags(write=False)
        low.setflags(write=False)
        mid = f"m{len(self._masks):04d}"
        self._masks[mid] = MaskVersion(mask, low, box, points, labels, float(scores[winner]), parent_id, winner)
        self.counts["sam_outputs_created"] += 1
        return dict(mask_id=mid, parent_id=parent_id, active=False,
                    selection_rule="argmax_sam_self_score_first_tie", sam_output_index=winner)

    def _update(self, a):
        add, remove, replace = a.get("add", []), a.get("remove", []), a.get("replace", [])
        require(all(type(v) is list for v in (add, remove, replace)), "Updates must be lists")
        require(bool(add or remove or replace), "Empty mask update")
        for pair in replace:
            keys(pair, ("old_id", "new_id"))
        deleted = remove + [p["old_id"] for p in replace]
        inserted = add + [p["new_id"] for p in replace]
        for mid in deleted + inserted:
            identifier(mid)
            require(mid in self._masks, "Unknown mask in update")
        require(len(set(deleted)) == len(deleted) and len(set(inserted)) == len(inserted),
                "Repeated IDs in update")
        require(not set(deleted) & set(inserted), "Conflicting add/remove/replace")
        require(set(deleted) <= set(self._active), "Cannot remove or replace an inactive mask")
        require(not set(inserted) & set(self._active), "Cannot add an already active mask")
        # Rebuild the active set; never subtract pixels from an overlapping union.
        self._active = tuple(mid for mid in self._active if mid not in deleted) + tuple(inserted)
        return dict(active_ids=list(self._active))
