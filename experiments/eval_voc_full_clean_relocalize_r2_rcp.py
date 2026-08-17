"""VOC2012 trainval image-class full clean R2 evaluation with recall-enhanced candidate proposals.

Expands VOC SegmentationClass masks into image-class samples, then evaluates:
keep, switch_box_i, switch_box_i_center, and refine_box_mask candidates.
GT is used only for metrics after each candidate has been executed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


VOC_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow", "diningtable", "dog",
    "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
    "train", "tvmonitor",
]


def box_area(box) -> float:
    return max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))


def box_iou(a, b) -> float:
    x1, y1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    x2, y2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return inter / max(box_area(a) + box_area(b) - inter, 1e-6)


def mask_iou(mask, gt) -> float:
    mask, gt = mask.astype(bool), gt.astype(bool)
    return float(np.count_nonzero(mask & gt) / max(np.count_nonzero(mask | gt), 1))


def load_rows(voc_root: Path, max_samples: int) -> list[dict]:
    ids = []
    for split in ("train", "val"):
        ids.extend((voc_root / "ImageSets/Segmentation" / f"{split}.txt").read_text().split())
    rows = []
    for image_id in ids:
        cls_mask_path = voc_root / "SegmentationClass" / f"{image_id}.png"
        arr = np.asarray(Image.open(cls_mask_path))
        for label in sorted(int(x) for x in np.unique(arr)):
            if 1 <= label <= 20:
                class_name = VOC_CLASSES[label]
                rows.append({
                    "image_id": f"{image_id}_{class_name}",
                    "voc_image_id": image_id,
                    "class_id": label,
                    "class_name": class_name,
                    "instruction": f"segment the {class_name.replace('_', ' ')}",
                    "image_path": str(voc_root / "JPEGImages" / f"{image_id}.jpg"),
                    "gt_mask_path": str(cls_mask_path),
                })
    return rows[:max_samples] if max_samples > 0 else rows


def load_image_gt(row: dict) -> tuple[np.ndarray, np.ndarray]:
    image = np.asarray(Image.open(row["image_path"]).convert("RGB"))
    cls_mask = np.asarray(Image.open(row["gt_mask_path"]))
    gt = cls_mask == int(row["class_id"])
    return image, gt


def detect(model, processor, image, text, device, threshold, max_candidates, nms_iou):
    inputs = processor(text=[[text]], images=Image.fromarray(image), return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs)
    target_sizes = torch.tensor([[image.shape[0], image.shape[1]]], device=device)
    result = processor.post_process_grounded_object_detection(
        outputs=outputs,
        target_sizes=target_sizes,
        threshold=threshold,
        text_labels=[[text]],
    )[0]
    boxes = result["boxes"].detach().float().cpu().numpy()
    scores = result["scores"].detach().float().cpu().numpy()
    if len(boxes) == 0:
        return boxes.reshape(0, 4), scores
    order = np.argsort(-scores)
    kept = []
    for index in order:
        if any(box_iou(boxes[index], boxes[old]) > nms_iou for old in kept):
            continue
        kept.append(int(index))
        if len(kept) >= max_candidates:
            break
    return boxes[kept], scores[kept]


def prompt_mask(predictor, params: dict) -> tuple[np.ndarray | None, float]:
    inputs = {}
    if "box" in params:
        inputs["box"] = np.asarray(params["box"], dtype=np.float32)
    points, labels = [], []
    point = params.get("point")
    if point is not None:
        points.append(point)
        labels.append(1)
    if points:
        inputs["point_coords"] = np.asarray(points, dtype=np.float32)
        inputs["point_labels"] = np.asarray(labels, dtype=np.int32)
    if not inputs:
        return None, 0.0
    masks, scores, _ = predictor.predict(**inputs, multimask_output=True)
    best = int(np.argmax(scores))
    return masks[best].astype(np.float32), float(scores[best])


def mask_box(mask: np.ndarray, pad_ratio: float = 0.03) -> list[float] | None:
    ys, xs = np.nonzero(mask > 0.5)
    if len(xs) == 0:
        return None
    height, width = mask.shape
    pad_x = max(4, round(width * pad_ratio))
    pad_y = max(4, round(height * pad_ratio))
    return [
        float(max(0, xs.min() - pad_x)),
        float(max(0, ys.min() - pad_y)),
        float(min(width - 1, xs.max() + 1 + pad_x)),
        float(min(height - 1, ys.max() + 1 + pad_y)),
    ]


def make_candidates(r1_params: dict, r1_mask: np.ndarray, boxes: np.ndarray, scores: np.ndarray) -> list[dict]:
    candidates = [{
        "name": "keep",
        "params": json.loads(json.dumps(r1_params)),
        "detector_score": float(scores[0]) if len(scores) else 0.0,
        "source_index": 0,
    }]
    for index, (box, score) in enumerate(zip(boxes, scores)):
        box_list = box.astype(float).tolist()
        candidates.append({
            "name": f"switch_box_{index}",
            "params": {"box": box_list},
            "detector_score": float(score),
            "source_index": int(index),
        })
        candidates.append({
            "name": f"switch_box_{index}_center",
            "params": {"box": box_list, "point": [(box_list[0] + box_list[2]) / 2.0, (box_list[1] + box_list[3]) / 2.0]},
            "detector_score": float(score),
            "source_index": int(index),
        })
    rbox = mask_box(r1_mask)
    if rbox is not None:
        candidates.append({
            "name": "refine_box_mask",
            "params": {"box": rbox},
            "detector_score": float(scores[0]) if len(scores) else 0.0,
            "source_index": 0,
        })
    return candidates


VOC_ALIASES = {
    "aeroplane": ["airplane", "aircraft", "plane"],
    "bicycle": ["bike", "cycle"],
    "bird": ["small bird", "flying bird", "bird animal"],
    "boat": ["ship", "watercraft", "small boat"],
    "bottle": ["water bottle", "glass bottle", "plastic bottle"],
    "bus": ["city bus", "coach bus"],
    "car": ["automobile", "vehicle", "passenger car"],
    "cat": ["domestic cat", "cat animal"],
    "chair": ["seat", "dining chair"],
    "cow": ["cattle", "cow animal"],
    "diningtable": ["dining table", "table"],
    "dog": ["dog animal", "domestic dog"],
    "horse": ["horse animal"],
    "motorbike": ["motorcycle", "motor bike"],
    "person": ["human", "people", "man", "woman"],
    "pottedplant": ["potted plant", "plant in pot", "flower pot"],
    "sheep": ["sheep animal"],
    "sofa": ["couch", "sofa chair"],
    "train": ["rail train", "locomotive"],
    "tvmonitor": ["tv monitor", "television", "computer monitor"],
}


def merge_detections(detections, max_candidates, nms_iou):
    all_boxes, all_scores = [], []
    for boxes, scores in detections:
        for box, score in zip(boxes, scores):
            all_boxes.append(np.asarray(box, dtype=np.float32))
            all_scores.append(float(score))
    if not all_boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    boxes = np.stack(all_boxes, axis=0)
    scores = np.asarray(all_scores, dtype=np.float32)
    order = np.argsort(-scores)
    kept = []
    for index in order:
        if any(box_iou(boxes[index], boxes[old]) > nms_iou for old in kept):
            continue
        kept.append(int(index))
        if len(kept) >= max_candidates:
            break
    return boxes[kept], scores[kept]


def detect_rcp(model, processor, image, row, device, threshold, max_candidates, nms_iou, fallback_threshold):
    boxes, scores = detect(model, processor, image, row["instruction"], device, threshold, max_candidates, nms_iou)
    if len(boxes) > 0:
        return boxes, scores, "default"
    class_name = row.get("class_name", "")
    prompts = [row["instruction"]]
    prompts.extend(f"segment the {alias}" for alias in VOC_ALIASES.get(class_name, []))
    detections = []
    for prompt in prompts:
        b, s = detect(model, processor, image, prompt, device, fallback_threshold, max_candidates, nms_iou)
        if len(b) > 0:
            detections.append((b, s))
    boxes, scores = merge_detections(detections, max_candidates, nms_iou)
    return boxes, scores, "rcp_alias_lowthr" if len(boxes) else "none"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--voc-root", type=Path, required=True)
    parser.add_argument("--owlvit-path", type=Path, required=True)
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--detector-threshold", type=float, default=0.05)
    parser.add_argument("--max-candidates", type=int, default=8)
    parser.add_argument("--nms-iou", type=float, default=0.75)
    parser.add_argument("--fallback-threshold", type=float, default=0.005)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoProcessor, OwlViTForObjectDetection
    from segment_anything import SamPredictor, sam_model_registry

    rows = load_rows(args.voc_root, args.max_samples)
    processor = AutoProcessor.from_pretrained(args.owlvit_path, local_files_only=True)
    detector = OwlViTForObjectDetection.from_pretrained(
        args.owlvit_path, local_files_only=True, torch_dtype=torch.float16
    ).to(args.device).eval()
    sam = sam_model_registry["vit_b"](checkpoint=str(args.sam_checkpoint)).to(args.device)
    predictor = SamPredictor(sam)

    results = []
    for position, row in enumerate(rows, 1):
        image, gt = load_image_gt(row)
        boxes, scores, proposal_source = detect_rcp(
            detector, processor, image, row, args.device,
            args.detector_threshold, args.max_candidates, args.nms_iou, args.fallback_threshold,
        )
        if len(boxes) == 0:
            results.append({**row, "valid": False, "proposal_source": proposal_source, "r1_iou": 0.0, "policies": {}, "candidates": []})
            continue
        predictor.set_image(image)
        r1_params = {"box": boxes[0].astype(float).tolist()}
        r1_mask, r1_score = prompt_mask(predictor, r1_params)
        if r1_mask is None:
            predictor.reset_image()
            results.append({**row, "valid": False, "proposal_source": proposal_source, "r1_iou": 0.0, "policies": {}, "candidates": []})
            continue
        r1_iou = mask_iou(r1_mask, gt)

        candidates = []
        for item in make_candidates(r1_params, r1_mask, boxes, scores):
            if item["name"] == "keep":
                mask, sam_score = r1_mask, r1_score
            else:
                mask, sam_score = prompt_mask(predictor, item["params"])
                if mask is None:
                    continue
            record = dict(item)
            record["sam_score"] = sam_score
            record["iou"] = mask_iou(mask, gt)
            record.pop("params", None)
            candidates.append(record)
        predictor.reset_image()

        oracle = max(candidates, key=lambda item: item["iou"])
        keep = next(item for item in candidates if item["name"] == "keep")
        sam_best = max(candidates, key=lambda item: (item["sam_score"], item["name"] == "keep"))
        detector_best = max(candidates, key=lambda item: (item["detector_score"], item["name"] == "keep"))
        sam_gate = sam_best if sam_best["sam_score"] > keep["sam_score"] + 0.02 else keep
        policies = {
            "keep": keep,
            "detector_score": detector_best,
            "sam_score": sam_best,
            "sam_score_gate": sam_gate,
            "deployable_oracle": oracle,
        }
        results.append({
            **row,
            "valid": True,
            "proposal_source": proposal_source,
            "r1_iou": r1_iou,
            "candidate_count": len(candidates),
            "box_count": int(len(boxes)),
            "policies": {name: {"candidate": item["name"], "iou": item["iou"]} for name, item in policies.items()},
            "candidates": candidates,
        })
        if position % 25 == 0:
            print(f"evaluated {position}/{len(rows)}", flush=True)

    summary = {
        "samples": len(results),
        "valid": int(sum(row.get("valid", False) for row in results)),
        "detection_rate": float(np.mean([row.get("valid", False) for row in results])) if results else 0.0,
        "r1_iou": float(np.mean([row.get("r1_iou", 0.0) for row in results])) if results else 0.0,
        "proposal_sources": {name: int(sum(row.get("proposal_source") == name for row in results)) for name in sorted(set(row.get("proposal_source", "unknown") for row in results))},
    }
    for policy in ["keep", "detector_score", "sam_score", "sam_score_gate", "deployable_oracle"]:
        values = [
            row["policies"][policy]["iou"] if row.get("valid") and policy in row.get("policies", {}) else row.get("r1_iou", 0.0)
            for row in results
        ]
        summary[f"{policy}_iou"] = float(np.mean(values)) if values else 0.0
        summary[f"{policy}_delta"] = summary[f"{policy}_iou"] - summary["r1_iou"]
    (args.output_dir / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in results), encoding="utf-8")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
