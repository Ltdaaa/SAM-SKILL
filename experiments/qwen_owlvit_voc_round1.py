"""VOC Round-1 grounding with OWL-ViT proposals, Qwen selection, and SAM."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from qwen_voc_round1_grid_grounding import PROJECT_ROOT, load_image_and_target, load_voc_rows


COLORS = [(255, 40, 40), (30, 180, 70), (40, 100, 255), (230, 150, 20)]
SYSTEM_PROMPT = """You select the detection box matching a segmentation instruction.
The image contains candidate boxes labelled A, B, C, and D. Select the single
box that best covers the requested target instance. Reply exactly BOX=<letter>.
Do not output coordinates, explanations, or any other text."""


def target_selection_rule_text(rule: str) -> str:
    if rule == "largest":
        return (
            "Target-selection rule: if multiple instances match the instruction, "
            "select the largest visible same-class instance. Treat this rule and "
            "the original instruction as independent constraints."
        )
    return ""


def resolve_target_selection_rule(
    rule: str,
    boxes: np.ndarray,
    scores: np.ndarray,
    min_score_ratio: float = 0.5,
    max_pair_iou: float = 0.25,
) -> str:
    """Enable the largest-instance rule only for credible multi-instance scenes."""
    if rule != "conditional_largest":
        return rule
    if len(boxes) < 2 or len(scores) < 2:
        return "none"
    score_floor = float(np.max(scores)) * min_score_ratio
    eligible = [index for index, score in enumerate(scores) if float(score) >= score_floor]
    for offset, first in enumerate(eligible):
        for second in eligible[offset + 1 :]:
            if box_iou(boxes[first], boxes[second]) <= max_pair_iou:
                return "largest"
    return "none"


def target_text(row: dict[str, Any]) -> str:
    target = str(row.get("target_class", "")).strip().lower()
    return target or str(row.get("instruction") or row.get("text_instruction") or "object")


def load_domain_rows(args) -> list[dict[str, Any]]:
    if args.dataset == "voc":
        data_dir = args.data_dir or PROJECT_ROOT / "data/voc_two_round_full_2026-07-09"
        return load_voc_rows(data_dir, "point_center", args.max_samples, args.seed)

    default_dirs = {
        "kvasir": PROJECT_ROOT / "data/mixed_two_round_full_2026-06-10",
        "isic": PROJECT_ROOT / "data/isic_two_round_full_2026-07-09",
    }
    data_dir = args.data_dir or default_dirs[args.dataset]
    selected: dict[str, dict[str, Any]] = {}
    with (data_dir / "trajectories.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            domain = str(row.get("dataset_name", ""))
            if args.dataset == "kvasir" and domain != "kvasir":
                continue
            if args.dataset == "isic" and domain not in {"isic", "isic_raw"}:
                continue
            image_id = str(row["image_id"])
            variant = row.get("round1_step", {}).get("prompt_variant", "")
            current = selected.get(image_id)
            if current is None or variant == "point_center":
                selected[image_id] = row
    rows = list(selected.values())
    random.Random(args.seed).shuffle(rows)
    return rows if args.max_samples is None else rows[: args.max_samples]


def load_domain_image_and_target(row: dict[str, Any], dataset: str):
    if dataset == "voc":
        return load_image_and_target(row)

    image_path = Path(str(row.get("image_path", "")))
    mask_path = Path(str(row.get("gt_mask_path", "")))
    if not image_path.is_absolute():
        image_path = PROJECT_ROOT / image_path
    if not mask_path.is_absolute():
        mask_path = PROJECT_ROOT / mask_path
    if not image_path.exists() or not mask_path.exists():
        if dataset != "kvasir":
            raise FileNotFoundError(f"missing image/mask for {row['image_id']}")
        image_root = PROJECT_ROOT / "data/Kvasir-SEG/images"
        mask_root = PROJECT_ROOT / "data/Kvasir-SEG/masks"
        image_path = next(
            (image_root / f"{row['image_id']}{ext}" for ext in (".jpg", ".png", ".jpeg") if (image_root / f"{row['image_id']}{ext}").exists()),
            None,
        )
        mask_path = next(
            (mask_root / f"{row['image_id']}{ext}" for ext in (".jpg", ".png", ".jpeg") if (mask_root / f"{row['image_id']}{ext}").exists()),
            None,
        )
        if image_path is None or mask_path is None:
            raise FileNotFoundError(f"missing Kvasir image/mask for {row['image_id']}")
    image = np.asarray(Image.open(image_path).convert("RGB"))
    gt = np.asarray(Image.open(mask_path).convert("L")) > 127
    return image, gt, 1


def load_models(args):
    from transformers import (
        AutoProcessor,
        OwlViTForObjectDetection,
        Qwen2_5_VLForConditionalGeneration,
    )

    owl_processor = AutoProcessor.from_pretrained(args.owlvit_path, local_files_only=True)
    owl_model = OwlViTForObjectDetection.from_pretrained(
        args.owlvit_path, local_files_only=True, dtype=torch.float16
    ).to(args.detector_device).eval()
    qwen_processor = AutoProcessor.from_pretrained(
        args.qwen_path,
        trust_remote_code=True,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    qwen_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.qwen_path,
        device_map=args.qwen_device,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
    ).eval()
    return owl_model, owl_processor, qwen_model, qwen_processor


def box_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, float(box_a[2] - box_a[0])) * max(0.0, float(box_a[3] - box_a[1]))
    area_b = max(0.0, float(box_b[2] - box_b[0])) * max(0.0, float(box_b[3] - box_b[1]))
    return intersection / max(area_a + area_b - intersection, 1e-6)


def nms_topk(boxes: np.ndarray, scores: np.ndarray, top_k: int, nms_iou: float):
    order = np.argsort(-scores)
    kept = []
    for index in order:
        if any(box_iou(boxes[index], boxes[old]) > nms_iou for old in kept):
            continue
        kept.append(int(index))
        if len(kept) >= top_k:
            break
    return boxes[kept], scores[kept]


def detect_candidates(model, processor, image: np.ndarray, text: str, args):
    pil = Image.fromarray(image)
    inputs = processor(text=[[text]], images=pil, return_tensors="pt")
    inputs = {key: value.to(args.detector_device) for key, value in inputs.items()}
    with torch.inference_mode():
        outputs = model(**inputs)
    target_sizes = torch.tensor([[image.shape[0], image.shape[1]]], device=args.detector_device)
    if hasattr(processor, "post_process_grounded_object_detection"):
        result = processor.post_process_grounded_object_detection(
            outputs=outputs,
            target_sizes=target_sizes,
            threshold=args.detector_threshold,
            text_labels=[[text]],
        )[0]
    else:
        result = processor.post_process_object_detection(
            outputs=outputs,
            target_sizes=target_sizes,
            threshold=args.detector_threshold,
        )[0]
    boxes = result["boxes"].detach().float().cpu().numpy()
    scores = result["scores"].detach().float().cpu().numpy()
    if len(boxes) == 0:
        return boxes.reshape(0, 4), scores
    boxes, scores = nms_topk(boxes, scores, args.max_candidates, args.nms_iou)
    return boxes, scores


def render_candidates(image: np.ndarray, boxes: np.ndarray) -> Image.Image:
    canvas = Image.fromarray(image).copy()
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    width = max(2, int(round(min(canvas.size) / 160)))
    for index, box in enumerate(boxes):
        label = chr(ord("A") + index)
        color = COLORS[index % len(COLORS)]
        xy = tuple(float(value) for value in box)
        draw.rectangle(xy, outline=color, width=width)
        x, y = max(0, int(box[0])), max(0, int(box[1]) - 18)
        bounds = draw.textbbox((x + 3, y + 2), label, font=font)
        draw.rectangle((x, y, bounds[2] + 3, bounds[3] + 2), fill=color)
        draw.text((x + 3, y + 2), label, fill=(255, 255, 255), font=font)
    return canvas


def qwen_select(
    model,
    processor,
    marked_image: Image.Image,
    instruction: str,
    count: int,
    args,
    selection_rule: str | None = None,
):
    labels = ", ".join(chr(ord("A") + index) for index in range(count))
    selection_rule = target_selection_rule_text(
        selection_rule or getattr(args, "target_selection_rule", "none")
    )
    user_text = f"Segmentation instruction: {instruction}\n"
    if selection_rule:
        user_text += f"{selection_rule}\n"
    user_text += f"Available boxes: {labels}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": marked_image},
                {
                    "type": "text",
                    "text": user_text,
                },
            ],
        },
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[marked_image], padding=True, return_tensors="pt")
    inputs = {key: value.to(args.qwen_device) if hasattr(value, "to") else value for key, value in inputs.items()}
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=8, do_sample=False, use_cache=True)
    generated = generated[:, inputs["input_ids"].shape[1] :]
    response = processor.batch_decode(
        generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()
    match = re.search(r"BOX\s*=\s*([A-D])", response.upper())
    if not match:
        return None, response
    index = ord(match.group(1)) - ord("A")
    return (index if index < count else None), response


def gt_box(gt: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(gt)
    return np.asarray([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)


def mask_iou(mask: np.ndarray, gt: np.ndarray) -> float:
    mask = mask.astype(bool)
    return float(np.count_nonzero(mask & gt) / max(np.count_nonzero(mask | gt), 1))


def run_sam(predictor, image: np.ndarray, gt: np.ndarray, box: np.ndarray):
    predictor.set_image(image)
    masks_box, scores_box, _ = predictor.predict(box=box.astype(np.float32), multimask_output=True)
    center = np.asarray([[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]], dtype=np.float32)
    masks_pb, scores_pb, _ = predictor.predict(
        point_coords=center,
        point_labels=np.ones(1, dtype=np.int32),
        box=box.astype(np.float32),
        multimask_output=True,
    )
    predictor.reset_image()
    return {
        "box_iou": mask_iou(masks_box[int(np.argmax(scores_box))], gt),
        "point_box_iou": mask_iou(masks_pb[int(np.argmax(scores_pb))], gt),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("voc", "kvasir", "isic"), default="voc")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--owlvit-path", type=Path, default=PROJECT_ROOT / "models/owlvit-base-patch32")
    parser.add_argument("--qwen-path", type=Path, default=PROJECT_ROOT / "models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--sam-checkpoint", type=Path, default=PROJECT_ROOT / "models/sam_vit_b_01ec64.pth")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/qwen_owlvit_voc_smoke")
    parser.add_argument("--max-samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-candidates", type=int, default=4)
    parser.add_argument(
        "--target-selection-rule",
        choices=("none", "largest", "conditional_largest"),
        default="none",
    )
    parser.add_argument("--multi-instance-score-ratio", type=float, default=0.5)
    parser.add_argument("--multi-instance-max-iou", type=float, default=0.25)
    parser.add_argument("--detector-threshold", type=float, default=0.05)
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--detector-device", default="cuda:1")
    parser.add_argument("--qwen-device", default="cuda:1")
    parser.add_argument("--sam-device", default="cuda:1")
    parser.add_argument("--attn-implementation", default="eager")
    parser.add_argument("--min-pixels", type=int, default=224 * 224)
    parser.add_argument("--max-pixels", type=int, default=224 * 448)
    parser.add_argument("--save-visuals", type=int, default=12)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_domain_rows(args)

    owl_model, owl_processor, qwen_model, qwen_processor = load_models(args)
    from segment_anything import SamPredictor, sam_model_registry

    sam = sam_model_registry["vit_b"](checkpoint=str(args.sam_checkpoint)).to(args.sam_device)
    predictor = SamPredictor(sam)
    results = []
    visuals_dir = args.output_dir / "visuals"
    visuals_dir.mkdir(exist_ok=True)

    for index, row in enumerate(rows, start=1):
        image, gt, instance_count = load_domain_image_and_target(row, args.dataset)
        text = target_text(row)
        boxes, scores = detect_candidates(owl_model, owl_processor, image, text, args)
        effective_rule = resolve_target_selection_rule(
            args.target_selection_rule,
            boxes,
            scores,
            args.multi_instance_score_ratio,
            args.multi_instance_max_iou,
        )
        item = {
            "image_id": row["image_id"],
            "target_class": text,
            "same_class_instances": instance_count,
            "baseline_r1_iou": row.get("round1_step", {}).get("iou"),
            "candidate_count": int(len(boxes)),
            "detector_scores": scores.tolist(),
            "target_selection_rule": effective_rule,
        }
        if len(boxes) == 0:
            item.update({"parsed": False, "qwen_box_iou": 0.0, "qwen_point_box_iou": 0.0})
            results.append(item)
            continue

        marked = render_candidates(image, boxes)
        selected, response = qwen_select(
            qwen_model, qwen_processor, marked,
            row.get("instruction") or row.get("text_instruction", text),
            len(boxes), args, selection_rule=effective_rule,
        )
        truth_box = gt_box(gt)
        candidate_gt_ious = [box_iou(box, truth_box) for box in boxes]
        oracle = int(np.argmax(candidate_gt_ious))
        detector_metrics = run_sam(predictor, image, gt, boxes[0])
        oracle_metrics = run_sam(predictor, image, gt, boxes[oracle])
        item.update(
            {
                "qwen_response": response,
                "parsed": selected is not None,
                "selected_index": selected,
                "oracle_index": oracle,
                "candidate_gt_box_ious": candidate_gt_ious,
                "top1_box_iou": detector_metrics["box_iou"],
                "top1_point_box_iou": detector_metrics["point_box_iou"],
                "oracle_box_iou": oracle_metrics["box_iou"],
                "oracle_point_box_iou": oracle_metrics["point_box_iou"],
            }
        )
        if selected is None:
            item.update({"qwen_box_iou": 0.0, "qwen_point_box_iou": 0.0})
        else:
            qwen_metrics = run_sam(predictor, image, gt, boxes[selected])
            item.update(
                {
                    "qwen_box_iou": qwen_metrics["box_iou"],
                    "qwen_point_box_iou": qwen_metrics["point_box_iou"],
                    "qwen_selected_oracle": selected == oracle,
                }
            )
        if index <= args.save_visuals:
            marked.save(visuals_dir / f"{row['image_id']}.jpg")
        results.append(item)
        if index % 10 == 0:
            print(f"evaluated {index}/{len(rows)}")

    def mean(key: str) -> float:
        return float(np.mean([float(row.get(key, 0.0) or 0.0) for row in results]))

    summary = {
        "dataset": args.dataset,
        "samples": len(results),
        "mean_baseline_r1_iou": mean("baseline_r1_iou"),
        "detection_recall": float(np.mean([row["candidate_count"] > 0 for row in results])),
        "qwen_parse_rate": float(np.mean([row.get("parsed", False) for row in results])),
        "qwen_oracle_selection_rate": float(
            np.mean([row.get("qwen_selected_oracle", False) for row in results])
        ),
        "mean_detector_top1_box_iou": mean("top1_box_iou"),
        "mean_qwen_box_iou": mean("qwen_box_iou"),
        "mean_qwen_point_box_iou": mean("qwen_point_box_iou"),
        "mean_oracle_candidate_box_iou": mean("oracle_box_iou"),
        "mean_oracle_candidate_point_box_iou": mean("oracle_point_box_iou"),
        "note": "OWL-ViT proposes open-vocabulary boxes; Qwen selects one labelled candidate; SAM executes box or point+box.",
    }
    (args.output_dir / "rows.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in results), encoding="utf-8"
    )
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
