"""Lazy local-model adapters. Importing this module loads no torch or weights."""
from pathlib import Path
import hashlib
import json

import numpy as np

from .contracts import box_pixels, keys, number, require


def image_digest(image):
    return hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()


def checked_detections(boxes, scores, shape):
    b, s = np.asarray(boxes, dtype=float), np.asarray(scores, dtype=float)
    if b.size == 0:
        b = b.reshape(0, 4)
    require(b.ndim == 2 and b.shape[1] == 4 and s.shape == (len(b),), "Box/score mismatch")
    require(np.isfinite(s).all() and ((s >= 0) & (s <= 1)).all(), "Invalid detector scores")
    for box in b:
        box_pixels(box.tolist(), "pixel", shape)
    order = np.argsort(-s, kind="stable")
    return b[order].copy(), s[order].copy()


def nms(boxes, scores, threshold, maximum):
    """Stable score ordering; suppression uses only box IoU, never GT."""
    require(0 <= threshold <= 1 and type(maximum) is int and maximum > 0, "Invalid NMS settings")
    remaining = list(np.argsort(-scores, kind="stable"))
    keep = []
    while remaining and len(keep) < maximum:
        i, *remaining = remaining
        keep.append(i)
        rest = []
        for j in remaining:
            lo = np.maximum(boxes[i, :2], boxes[j, :2])
            hi = np.minimum(boxes[i, 2:], boxes[j, 2:])
            intersection = float(np.prod(np.maximum(hi - lo, 0)))
            union = (float(np.prod(boxes[i, 2:] - boxes[i, :2])) +
                     float(np.prod(boxes[j, 2:] - boxes[j, :2])) - intersection)
            if intersection / union <= threshold:
                rest.append(j)
        remaining = rest
    return boxes[keep].copy(), scores[keep].copy()


class CachedLocator:
    """Full-image replay only; never pretend a cache is a new ROI detector run."""
    def __init__(self, record):
        keys(record, ("schema", "image_rgb_sha256", "image_shape", "target", "boxes", "scores"))
        require(record["schema"] == "skillsam_locator_cache_v1", "Unknown locator cache")
        self.record = json.loads(json.dumps(record, allow_nan=False))
        self.info = {"kind": "cached_full_image", "is_live_detector": False,
                     "record_sha256": hashlib.sha256(json.dumps(
                         self.record, sort_keys=True).encode()).hexdigest()}

    def locate(self, image, target, region=None):
        require(region is None, "Cached locator cannot re-detect a cropped region")
        r = self.record
        require(r["image_rgb_sha256"] == image_digest(image) and
                r["image_shape"] == list(image.shape[:2]) and r["target"] == target,
                "Locator cache image/task mismatch")
        return checked_detections(r["boxes"], r["scores"], image.shape[:2])


class OwlViTLocator:
    def __init__(self, model_dir, device, threshold=.05, nms_iou=.75):
        root = Path(model_dir).resolve()
        require(root.is_dir(), "Explicit local OWL-ViT model directory required")
        require(type(device) is str and bool(device), "Explicit detector device required")
        self.threshold, self.nms_iou = number(threshold), number(nms_iou)
        require(0 <= self.threshold <= 1 and 0 <= self.nms_iou <= 1, "Invalid detector settings")
        import torch
        from transformers import OwlViTForObjectDetection, OwlViTProcessor
        self.torch, self.device = torch, device
        self.processor = OwlViTProcessor.from_pretrained(str(root), local_files_only=True)
        self.model = OwlViTForObjectDetection.from_pretrained(
            str(root), local_files_only=True).to(device).eval()
        self.model.requires_grad_(False)
        self.info = {"kind": "owlvit", "is_live_detector": True, "model_dir": str(root),
                     "device": device, "threshold": self.threshold, "nms_iou": self.nms_iou,
                     "text_template": "exact_target_no_alias_fallback"}

    def locate(self, image, target, region=None):
        from PIL import Image
        h, w = image.shape[:2]
        if region is None:
            x1, y1, x2, y2 = 0, 0, w, h
        else:
            box_pixels(list(region), "pixel", (h, w))
            x1, y1 = np.floor(region[:2]).astype(int)
            x2, y2 = np.ceil(region[2:]).astype(int)
        crop = Image.fromarray(image[y1:y2, x1:x2])
        inputs = self.processor(text=[[target]], images=crop, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.post_process_grounded_object_detection(
            outputs=outputs, target_sizes=self.torch.tensor([(crop.height, crop.width)]),
            threshold=self.threshold, text_labels=[[target]])[0]
        boxes = result["boxes"].detach().cpu().numpy().astype(float)
        scores = result["scores"].detach().cpu().numpy().astype(float)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, crop.width) + x1
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, crop.height) + y1
        valid = (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
        boxes, scores = checked_detections(boxes[valid], scores[valid], (h, w))
        # Session applies the explicit per-call proposal budget after NMS.
        return nms(boxes, scores, self.nms_iou, max(1, len(boxes)))


class SamBackend:
    def __init__(self, checkpoint, model_type, device):
        path = Path(checkpoint).resolve()
        require(path.is_file(), "Explicit local SAM checkpoint required")
        require(model_type in ("vit_b", "vit_l", "vit_h"), "Unknown SAM model type")
        require(type(device) is str and bool(device), "Explicit SAM device required")
        import torch
        from segment_anything import SamPredictor, sam_model_registry
        self.torch = torch
        model = sam_model_registry[model_type](checkpoint=str(path)).to(device).eval()
        model.requires_grad_(False)
        self.predictor = SamPredictor(model)
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        self.info = {"kind": "sam", "model_type": model_type, "checkpoint": str(path),
                     "checkpoint_sha256": digest.hexdigest(), "device": device, "frozen": True}

    def set_image(self, image):
        with self.torch.inference_mode():
            self.predictor.set_image(image)

    def predict(self, **kwargs):
        with self.torch.inference_mode():
            return self.predictor.predict(**kwargs)
