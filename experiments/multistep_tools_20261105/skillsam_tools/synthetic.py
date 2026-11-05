"""Invented toy data and fake outputs; these are NOT segmentation models."""
from copy import deepcopy

import numpy as np


class FakeLocator:
    info = {"kind": "synthetic_fake", "is_live_detector": False}

    def __init__(self, boxes=None, scores=None):
        self.boxes = [[1, 1, 6, 6], [4, 2, 9, 7]] if boxes is None else boxes
        self.scores = [.9, .8] if scores is None else scores
        self.calls = []

    def locate(self, image, target, region=None):
        self.calls.append(dict(target=target, region=region))
        return self.boxes, self.scores


class FakePredictor:
    info = {"kind": "synthetic_fake", "frozen": True}

    def __init__(self):
        self.encoder_calls, self.calls = 0, []

    def set_image(self, image):
        self.shape = image.shape[:2]
        self.encoder_calls += 1

    def predict(self, **kwargs):
        self.calls.append(deepcopy(kwargs))
        mask = np.zeros(self.shape, bool)
        box = kwargs["box"]
        if box is not None:
            x1, y1, x2, y2 = np.floor(box).astype(int)
            mask[y1:y2, x1:x2] = True
        if kwargs["point_coords"] is not None:
            for (x, y), label in zip(kwargs["point_coords"], kwargs["point_labels"]):
                mask[int(y), int(x)] = bool(label)
        logits = np.stack([np.full((256, 256), v, np.float32) for v in (-1., 2., 0.)])
        return np.stack((~mask, mask, np.zeros_like(mask))), np.array([.1, .9, .2]), logits


def action(tool, **arguments):
    return dict(tool=tool, arguments=arguments)


def demo_session():
    from .session import ToolSession
    session = ToolSession(np.full((8, 10, 3), 127, np.uint8), "all toy objects",
                          FakePredictor(), FakeLocator(), query_id="synthetic_demo")
    actions = [
        action("locate"),
        action("segment_box", box_id="b0000"),
        action("update_masks", add=["m0000"]),
        action("segment_box_point", box_id="b0001", positive_points=[[6, 4]], coordinate_space="pixel"),
        action("update_masks", add=["m0001"]),
        action("refine", mask_id="m0000", negative_points=[[2, 2]], coordinate_space="pixel"),
        action("update_masks", replace=[dict(old_id="m0000", new_id="m0002")]),
        action("stop"),
    ]
    for step in actions:
        session.execute(step)
    return session
