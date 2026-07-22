"""Clean FSS Round-2 relocalization from deployable OWL-ViT candidates.

No GT is used to generate candidates. GT is only used after execution to report
IoU. Candidate pool:

* keep current R1 mask
* switch_to_box_i for OWL-ViT top-k boxes
* switch_to_box_i_center for each box plus its center point
* refine_box_mask from the current R1 mask bounding box
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image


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


def load_rows(data_dir: Path, max_samples: int, seed: int, prompt_template: str) -> list[dict]:
    rows = []
    for class_dir in sorted(path for path in data_dir.iterdir() if path.is_dir()):
        image_dir = class_dir / "target_images"
        mask_dir = class_dir / "target_masks"
        if not image_dir.is_dir() or not mask_dir.is_dir():
            continue
        class_name = class_dir.name
        for mask_path in sorted(mask_dir.glob("*.png")):
            image_path = None
            for suffix in (".jpg", ".jpeg", ".png"):
                candidate = image_dir / f"{mask_path.stem}{suffix}"
                if candidate.exists():
                    image_path = candidate
                    break
            if image_path is None:
                continue
            rows.append({
                "image_id": mask_path.stem,
                "class_name": class_name,
                "instruction": prompt_template.format(class_words=class_name.replace("_", " ")),
                "image_path": str(image_path),
                "gt_mask_path": str(mask_path),
            })
    random.Random(seed).shuffle(rows)
    return rows[:max_samples] if max_samples > 0 else rows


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
    for point in params.get("points", []):
        points.append(point)
        labels.append(1)
    for point in params.get("negative_points", []):
        points.append(point)
        labels.append(0)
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


def make_clean_candidates(r1_params: dict, r1_mask: np.ndarray, boxes: np.ndarray, scores: np.ndarray) -> list[dict]:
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
            "params": {
                "box": box_list,
                "point": [(box_list[0] + box_list[2]) / 2.0, (box_list[1] + box_list[3]) / 2.0],
            },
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


def choose_detector(candidates: list[dict]) -> dict:
    return max(candidates, key=lambda item: (item["detector_score"], item["name"] == "keep"))


def choose_sam(candidates: list[dict]) -> dict:
    return max(candidates, key=lambda item: (item["sam_score"], item["name"] == "keep"))


def choose_sam_non_degrade(candidates: list[dict], keep_iou_proxy=False) -> dict:
    # Inference-safe conservative baseline: only switch when SAM score is higher
    # than keep by a small margin.
    keep = next(item for item in candidates if item["name"] == "keep")
    best = choose_sam(candidates)
    return best if best["sam_score"] > keep["sam_score"] + 0.02 else keep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--owlvit-path", type=Path, required=True)
    parser.add_argument("--sam-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--detector-threshold", type=float, default=0.01)
    parser.add_argument("--max-candidates", type=int, default=8)
    parser.add_argument("--nms-iou", type=float, default=0.75)
    parser.add_argument("--prompt-template", default="segment the {class_words} foreground object")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoProcessor, OwlViTForObjectDetection
    from segment_anything import SamPredictor, sam_model_registry

    rows = load_rows(args.data_dir, args.max_samples, args.seed, args.prompt_template)
    processor = AutoProcessor.from_pretrained(args.owlvit_path, local_files_only=True)
    detector = OwlViTForObjectDetection.from_pretrained(
        args.owlvit_path, local_files_only=True, dtype=torch.float16
    ).to(args.device).eval()
    sam = sam_model_registry["vit_b"](checkpoint=str(args.sam_checkpoint)).to(args.device)
    predictor = SamPredictor(sam)

    results = []
    for position, row in enumerate(rows, 1):
        image = np.asarray(Image.open(row["image_path"]).convert("RGB"))
        gt = np.asarray(Image.open(row["gt_mask_path"]).convert("L")) > 127
        boxes, scores = detect(
            detector, processor, image, row["instruction"], args.device,
            args.detector_threshold, args.max_candidates, args.nms_iou,
        )
        if len(boxes) == 0:
            results.append({**row, "valid": False, "r1_iou": 0.0, "policies": {}, "candidates": []})
            continue
        predictor.set_image(image)
        r1_params = {"box": boxes[0].astype(float).tolist()}
        r1_mask, r1_score = prompt_mask(predictor, r1_params)
        if r1_mask is None:
            predictor.reset_image()
            results.append({**row, "valid": False, "r1_iou": 0.0, "policies": {}, "candidates": []})
            continue
        r1_iou = mask_iou(r1_mask, gt)

        candidates = []
        for item in make_clean_candidates(r1_params, r1_mask, boxes, scores):
            if item["name"] == "keep":
                mask, sam_score = r1_mask, r1_score
            else:
                mask, sam_score = prompt_mask(predictor, item["params"])
                if mask is None:
                    continue
            record = dict(item)
            record["sam_score"] = sam_score
            record["iou"] = mask_iou(mask, gt)
            candidates.append(record)
        predictor.reset_image()

        oracle = max(candidates, key=lambda item: item["iou"])
        detector_choice = choose_detector(candidates)
        sam_choice = choose_sam(candidates)
        sam_gate_choice = choose_sam_non_degrade(candidates)
        policies = {
            "keep": next(item for item in candidates if item["name"] == "keep"),
            "detector_score": detector_choice,
            "sam_score": sam_choice,
            "sam_score_gate": sam_gate_choice,
            "deployable_oracle": oracle,
        }
        results.append({
            **row,
            "valid": True,
            "r1_iou": r1_iou,
            "candidate_count": len(candidates),
            "box_count": int(len(boxes)),
            "policies": {name: {"candidate": item["name"], "iou": item["iou"]} for name, item in policies.items()},
            "candidates": [{
                "name": item["name"],
                "iou": item["iou"],
                "sam_score": item["sam_score"],
                "detector_score": item["detector_score"],
                "source_index": item["source_index"],
            } for item in candidates],
        })
        if position % 25 == 0:
            print(f"evaluated {position}/{len(rows)}", flush=True)

    summary = {
        "samples": len(results),
        "valid": int(sum(row.get("valid", False) for row in results)),
        "detection_rate": float(np.mean([row.get("valid", False) for row in results])) if results else 0.0,
        "mean_box_count": float(np.mean([row.get("box_count", 0) for row in results])) if results else 0.0,
        "mean_candidate_count": float(np.mean([row.get("candidate_count", 0) for row in results])) if results else 0.0,
        "r1_iou": float(np.mean([row.get("r1_iou", 0.0) for row in results])) if results else 0.0,
    }
    for policy in ["keep", "detector_score", "sam_score", "sam_score_gate", "deployable_oracle"]:
        values = [
            row["policies"][policy]["iou"] if row.get("valid") and policy in row.get("policies", {}) else row.get("r1_iou", 0.0)
            for row in results
        ]
        summary[f"{policy}_iou"] = float(np.mean(values)) if values else 0.0
        summary[f"{policy}_delta"] = summary[f"{policy}_iou"] - summary["r1_iou"]
    summary["policy_actions"] = {
        policy: {
            name: sum(
                1 for row in results
                if row.get("valid") and row.get("policies", {}).get(policy, {}).get("candidate") == name
            )
            for name in sorted({
                row.get("policies", {}).get(policy, {}).get("candidate")
                for row in results if row.get("valid") and policy in row.get("policies", {})
            })
        }
        for policy in ["detector_score", "sam_score", "sam_score_gate", "deployable_oracle"]
    }
    (args.output_dir / "rows.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in results), encoding="utf-8"
    )
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
