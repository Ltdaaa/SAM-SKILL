"""Evaluate Qwen as a text-to-location module before SAM Round 1.

Qwen receives a clean VOC image with a labelled coarse grid and a target
instruction. It selects one cell instead of regressing pixel coordinates.
The Skill layer deterministically compiles that cell into a SAM point, box, or
point+box prompt. The script also evaluates an oracle cell to separate Qwen
grounding errors from limitations of the coarse Skill-to-SAM interface.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path("/datanas01/nas01/Student-home/2025M_ZhangYang/SKILL")

VOC_CLASS_IDS = {
    "aeroplane": 1,
    "bicycle": 2,
    "bird": 3,
    "boat": 4,
    "bottle": 5,
    "bus": 6,
    "car": 7,
    "cat": 8,
    "chair": 9,
    "cow": 10,
    "diningtable": 11,
    "dog": 12,
    "horse": 13,
    "motorbike": 14,
    "person": 15,
    "pottedplant": 16,
    "sheep": 17,
    "sofa": 18,
    "train": 19,
    "tvmonitor": 20,
}

SYSTEM_PROMPT = """You are the spatial grounding module of an image segmentation system.
The image is divided into a labelled grid. Locate the most prominent instance
that matches the segmentation instruction. Choose up to three DISTINCT cells
whose CENTERS are safely inside that target, prioritizing cells that cover the
target. Reply with exactly CELLS=<cell1>,<cell2>,<cell3>, omitting unused cells.
Example: CELLS=C4,D4. Do not output coordinates, JSON, explanations, or extra words."""


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_voc_rows(
    data_dir: Path,
    baseline_variant: str,
    max_samples: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    """Load one deterministic state per image, preferring the baseline variant."""
    selected: dict[str, dict[str, Any]] = {}
    with (data_dir / "trajectories.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("dataset_name") != "voc":
                continue
            image_id = str(row["image_id"])
            current = selected.get(image_id)
            variant = row.get("round1_step", {}).get("prompt_variant", "")
            if current is None or variant == baseline_variant:
                selected[image_id] = row
    rows = list(selected.values())
    rng = random.Random(seed)
    rng.shuffle(rows)
    return rows if max_samples is None else rows[:max_samples]


def _majority_class(class_mask: np.ndarray, region: np.ndarray) -> int | None:
    values = class_mask[region]
    values = values[(values != 0) & (values != 255)]
    return int(np.bincount(values).argmax()) if values.size else None


def load_image_and_target(row: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, int]:
    """Reconstruct the same largest target instance used by the VOC builder."""
    from PIL import Image

    image = np.asarray(Image.open(resolve_path(row["image_path"])).convert("RGB"))
    object_path = resolve_path(row["gt_mask_path"])
    object_mask = np.asarray(Image.open(object_path), dtype=np.uint8)
    class_path = object_path.parent.parent / "SegmentationClass" / object_path.name
    class_mask = np.asarray(Image.open(class_path), dtype=np.uint8)
    target_id = VOC_CLASS_IDS.get(str(row.get("target_class", "")).lower())

    candidates: list[tuple[int, int]] = []
    same_class_count = 0
    for object_id in (int(value) for value in np.unique(object_mask)):
        if object_id in (0, 255):
            continue
        region = object_mask == object_id
        class_id = _majority_class(class_mask, region)
        if target_id is not None and class_id == target_id:
            same_class_count += 1
            candidates.append((int(np.count_nonzero(region)), object_id))

    if not candidates:
        for object_id in (int(value) for value in np.unique(object_mask)):
            if object_id not in (0, 255):
                region = object_mask == object_id
                candidates.append((int(np.count_nonzero(region)), object_id))
    if not candidates:
        raise ValueError(f"no VOC object instance found for {row['image_id']}")
    object_id = max(candidates)[1]
    return image, object_mask == object_id, same_class_count


def cell_name(row: int, col: int) -> str:
    return f"{chr(ord('A') + row)}{col + 1}"


def cell_bounds(cell: tuple[int, int], grid: int, width: int, height: int) -> tuple[int, int, int, int]:
    row, col = cell
    x1 = int(round(col * width / grid))
    x2 = int(round((col + 1) * width / grid))
    y1 = int(round(row * height / grid))
    y2 = int(round((row + 1) * height / grid))
    return x1, y1, x2, y2


def cell_center(cell: tuple[int, int], grid: int, width: int, height: int) -> tuple[float, float]:
    x1, y1, x2, y2 = cell_bounds(cell, grid, width, height)
    return (0.5 * (x1 + x2 - 1), 0.5 * (y1 + y2 - 1))


def expanded_cell_box(
    cell: tuple[int, int],
    grid: int,
    width: int,
    height: int,
    expand: float,
) -> list[float]:
    x1, y1, x2, y2 = cell_bounds(cell, grid, width, height)
    dx = (x2 - x1) * expand
    dy = (y2 - y1) * expand
    return [
        max(0.0, x1 - dx),
        max(0.0, y1 - dy),
        min(width - 1.0, x2 - 1.0 + dx),
        min(height - 1.0, y2 - 1.0 + dy),
    ]


def draw_labelled_grid(image: np.ndarray, grid: int):
    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    line_width = max(2, min(width, height) // 180)
    font_size = max(14, min(width, height) // 24)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", font_size
        )
    except OSError:
        font = ImageFont.load_default()

    for index in range(1, grid):
        x = int(round(index * width / grid))
        y = int(round(index * height / grid))
        draw.line((x, 0, x, height), fill=(255, 255, 255), width=line_width)
        draw.line((0, y, width, y), fill=(255, 255, 255), width=line_width)
        draw.line((x + line_width, 0, x + line_width, height), fill=(0, 0, 0), width=1)
        draw.line((0, y + line_width, width, y + line_width), fill=(0, 0, 0), width=1)

    for row in range(grid):
        for col in range(grid):
            x1, y1, _, _ = cell_bounds((row, col), grid, width, height)
            label = cell_name(row, col)
            box = draw.textbbox((x1 + 3, y1 + 2), label, font=font, stroke_width=1)
            draw.rectangle((box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1), fill=(0, 0, 0))
            draw.text(
                (x1 + 3, y1 + 2),
                label,
                font=font,
                fill=(255, 255, 255),
                stroke_width=1,
                stroke_fill=(0, 0, 0),
            )
    return canvas


def parse_cells(response: str, grid: int, max_cells: int = 3) -> list[tuple[int, int]]:
    upper = response.upper().strip()
    max_letter = chr(ord("A") + grid - 1)
    pattern = rf"([{chr(65)}-{max_letter}])\s*[-_, ]?\s*([1-{grid}])\b"
    cells = []
    for match in re.finditer(pattern, upper):
        cell = (ord(match.group(1)) - ord("A"), int(match.group(2)) - 1)
        if cell not in cells:
            cells.append(cell)
        if len(cells) >= max_cells:
            break
    return cells


def build_user_prompt(instruction: str, grid: int) -> str:
    last_letter = chr(ord("A") + grid - 1)
    return (
        f"Segmentation instruction: {instruction}\n"
        f"The overlaid grid has rows A-{last_letter} from top to bottom and "
        f"columns 1-{grid} from left to right. Select up to three distinct "
        "cells covering the target and return them in priority order."
    )


def generate_cells(model, processor, grid_image, instruction: str, grid: int, device: str):
    import torch

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": grid_image},
                {"type": "text", "text": build_user_prompt(instruction, grid)},
            ],
        },
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[grid_image], padding=True, return_tensors="pt")
    inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=12, do_sample=False, use_cache=True)
    generated = generated[:, inputs["input_ids"].shape[1] :]
    response = processor.batch_decode(
        generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    return response, parse_cells(response, grid)


def oracle_cell(gt: np.ndarray, grid: int) -> tuple[int, int]:
    height, width = gt.shape
    best = None
    for row in range(grid):
        for col in range(grid):
            x1, y1, x2, y2 = cell_bounds((row, col), grid, width, height)
            region = gt[y1:y2, x1:x2]
            area = int(np.count_nonzero(region))
            center_x, center_y = cell_center((row, col), grid, width, height)
            center_hit = bool(gt[int(round(center_y)), int(round(center_x))])
            score = (center_hit, area)
            if best is None or score > best[0]:
                best = (score, (row, col))
    assert best is not None
    return best[1]


def cell_metrics(cell: tuple[int, int], gt: np.ndarray, grid: int) -> dict[str, float | bool]:
    height, width = gt.shape
    x1, y1, x2, y2 = cell_bounds(cell, grid, width, height)
    region = gt[y1:y2, x1:x2]
    x, y = cell_center(cell, grid, width, height)
    return {
        "cell_has_target": bool(np.any(region)),
        "cell_target_fraction": float(np.mean(region)) if region.size else 0.0,
        "point_hits_target": bool(gt[int(round(y)), int(round(x))]),
    }


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.count_nonzero(pred & gt) / max(np.count_nonzero(pred | gt), 1))


def union_cell_box(
    cells: list[tuple[int, int]], grid: int, width: int, height: int, expand: float
) -> list[float]:
    bounds = [cell_bounds(cell, grid, width, height) for cell in cells]
    x1 = min(item[0] for item in bounds)
    y1 = min(item[1] for item in bounds)
    x2 = max(item[2] for item in bounds)
    y2 = max(item[3] for item in bounds)
    dx = (x2 - x1) * expand
    dy = (y2 - y1) * expand
    return [
        max(0.0, x1 - dx),
        max(0.0, y1 - dy),
        min(width - 1.0, x2 - 1.0 + dx),
        min(height - 1.0, y2 - 1.0 + dy),
    ]


def run_sam_prompts(
    predictor, image: np.ndarray, cells: list[tuple[int, int]], grid: int, expand: float
):
    predictor.set_image(image)
    height, width = image.shape[:2]
    points = np.asarray(
        [cell_center(cell, grid, width, height) for cell in cells], dtype=np.float32
    )
    labels = np.ones(len(points), dtype=np.int32)
    box = np.asarray(union_cell_box(cells, grid, width, height, expand), dtype=np.float32)

    single_masks, single_scores, _ = predictor.predict(
        point_coords=points[:1], point_labels=labels[:1], multimask_output=True
    )
    single_point_mask = single_masks[int(np.argmax(single_scores))].astype(bool)
    topk_masks, topk_scores, _ = predictor.predict(
        point_coords=points, point_labels=labels, multimask_output=True
    )
    topk_point_mask = topk_masks[int(np.argmax(topk_scores))].astype(bool)
    box_mask, _, _ = predictor.predict(box=box, multimask_output=False)
    point_box_mask, _, _ = predictor.predict(
        point_coords=points, point_labels=labels, box=box, multimask_output=False
    )
    predictor.reset_image()
    return {
        "single_point": single_point_mask,
        "topk_point": topk_point_mask,
        "topk_box": box_mask[0].astype(bool),
        "topk_point_box": point_box_mask[0].astype(bool),
    }


def build_models(args):
    import torch
    from peft import PeftModel
    from segment_anything import SamPredictor, sam_model_registry
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        device_map=args.qwen_device,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
    )
    model = (
        PeftModel.from_pretrained(base_model, str(args.lora_path))
        if args.lora_path
        else base_model
    ).eval()
    sam = sam_model_registry["vit_b"](checkpoint=str(args.sam_checkpoint))
    sam.to(args.sam_device)
    return model, processor, SamPredictor(sam)


def _mean(rows: list[dict[str, Any]], key: str, missing_as_zero: bool = False) -> float | None:
    values = []
    for row in rows:
        value = row.get(key)
        if value is not None:
            values.append(float(value))
        elif missing_as_zero:
            values.append(0.0)
    return float(np.mean(values)) if values else None


def _save_visual(
    output_path: Path,
    grid_image,
    image: np.ndarray,
    gt: np.ndarray,
    predicted_cells: list[tuple[int, int]],
    oracle: tuple[int, int],
    qwen_masks: dict[str, np.ndarray] | None,
    response: str,
    grid: int,
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    width, height = image.shape[1], image.shape[0]

    def panel(mask: np.ndarray | None, title: str, color: tuple[int, int, int]):
        base = image.astype(np.float32).copy()
        if mask is not None:
            base[mask] = 0.55 * base[mask] + 0.45 * np.asarray(color)
        canvas = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle((0, 0, width, 28), fill=(0, 0, 0))
        draw.text((7, 6), title, fill=(255, 255, 255), font=ImageFont.load_default())
        return canvas

    grid_panel = grid_image.copy()
    draw = ImageDraw.Draw(grid_panel)
    for cell, color, line_width in [(oracle, (255, 230, 30), 4)] + [
        (cell, (20, 255, 40), 5) for cell in predicted_cells
    ]:
        x1, y1, x2, y2 = cell_bounds(cell, grid, width, height)
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=line_width)
    draw.rectangle((0, 0, width, 28), fill=(0, 0, 0))
    draw.text((7, 6), response[:60], fill=(255, 255, 255), font=ImageFont.load_default())

    point_mask = None if qwen_masks is None else qwen_masks["topk_point"]
    point_box_mask = None if qwen_masks is None else qwen_masks["topk_point_box"]
    panels = [
        grid_panel,
        panel(gt, "Ground truth", (0, 255, 255)),
        panel(point_mask, "Qwen Top-K cells -> SAM points", (255, 60, 60)),
        panel(point_box_mask, "Qwen Top-K cells -> SAM points+box", (60, 255, 80)),
    ]
    board = Image.new("RGB", (2 * width, 2 * height))
    for index, item in enumerate(panels):
        board.paste(item, ((index % 2) * width, (index // 2) * height))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    board.save(output_path, quality=90)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data/voc_two_round_full_2026-07-09")
    parser.add_argument("--model-path", type=Path, default=PROJECT_ROOT / "models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--lora-path", type=Path, default=None)
    parser.add_argument("--sam-checkpoint", type=Path, default=PROJECT_ROOT / "models/sam_vit_b_01ec64.pth")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs/qwen_voc_round1_grid_grounding")
    parser.add_argument("--qwen-device", default="cuda:1")
    parser.add_argument("--sam-device", default="cuda:1")
    parser.add_argument("--attn-implementation", default="eager")
    parser.add_argument("--min-pixels", type=int, default=224 * 224)
    parser.add_argument("--max-pixels", type=int, default=224 * 448)
    parser.add_argument("--grid", type=int, default=6)
    parser.add_argument("--box-expand", type=float, default=0.5)
    parser.add_argument("--baseline-variant", default="point_center")
    parser.add_argument("--max-samples", type=int, default=64)
    parser.add_argument("--max-cells", type=int, default=3)
    parser.add_argument("--save-visuals", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-ids-file", type=Path, default=None)
    args = parser.parse_args()

    if not 2 <= args.grid <= 9:
        parser.error("--grid must be between 2 and 9")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_voc_rows(args.data_dir, args.baseline_variant, args.max_samples, args.seed)
    if args.image_ids_file:
        allowed_ids = {
            str(item) for item in json.loads(args.image_ids_file.read_text(encoding="utf-8"))
        }
        rows = [row for row in rows if str(row["image_id"]) in allowed_ids]
    print(f"loaded {len(rows)} unique VOC images")
    model, processor, predictor = build_models(args)

    results: list[dict[str, Any]] = []
    for index, row in enumerate(rows, start=1):
        result: dict[str, Any] = {
            "image_id": row["image_id"],
            "target_class": row.get("target_class", ""),
            "instruction": row.get("instruction") or row.get("text_instruction", ""),
            "baseline_variant": row.get("round1_step", {}).get("prompt_variant"),
            "baseline_r1_iou": row.get("round1_step", {}).get("iou"),
        }
        try:
            image, gt, instance_count = load_image_and_target(row)
            result["same_class_instance_count"] = instance_count
            grid_image = draw_labelled_grid(image, args.grid)
            response, predicted_cells = generate_cells(
                model, processor, grid_image, result["instruction"], args.grid, args.qwen_device
            )
            oracle = oracle_cell(gt, args.grid)
            result["qwen_response"] = response
            predicted_cells = predicted_cells[: args.max_cells]
            result["predicted_cells"] = [cell_name(*cell) for cell in predicted_cells]
            result["predicted_cell"] = None if not predicted_cells else cell_name(*predicted_cells[0])
            result["oracle_cell"] = cell_name(*oracle)

            oracle_info = cell_metrics(oracle, gt, args.grid)
            result.update({f"oracle_{key}": value for key, value in oracle_info.items()})
            oracle_masks = run_sam_prompts(predictor, image, [oracle], args.grid, args.box_expand)
            for prompt_name, mask in oracle_masks.items():
                result[f"oracle_{prompt_name}_iou"] = iou(mask, gt)

            qwen_masks = None
            if predicted_cells:
                predicted = predicted_cells[0]
                predicted_info = cell_metrics(predicted, gt, args.grid)
                result.update(predicted_info)
                result["topk_contains_gt_reference_cell"] = oracle in predicted_cells
                result["topk_cell_contains_target"] = any(
                    bool(cell_metrics(cell, gt, args.grid)["cell_has_target"])
                    for cell in predicted_cells
                )
                result["cell_manhattan_error"] = min(
                    abs(cell[0] - oracle[0]) + abs(cell[1] - oracle[1])
                    for cell in predicted_cells
                )
                qwen_masks = run_sam_prompts(
                    predictor, image, predicted_cells, args.grid, args.box_expand
                )
                for prompt_name, mask in qwen_masks.items():
                    result[f"qwen_{prompt_name}_iou"] = iou(mask, gt)

            if index <= args.save_visuals:
                _save_visual(
                    args.output_dir / "visuals" / f"{row['image_id']}.jpg",
                    grid_image,
                    image,
                    gt,
                    predicted_cells,
                    oracle,
                    qwen_masks,
                    response,
                    args.grid,
                )
        except Exception as exc:
            result["error"] = repr(exc)
        results.append(result)
        print(
            f"{index}/{len(rows)} {result['image_id']} target={result['target_class']} "
            f"pred={result.get('predicted_cells')} oracle={result.get('oracle_cell')} "
            f"hit={result.get('point_hits_target')} topk_iou={result.get('qwen_topk_point_iou')}"
        )

    parsed = [row for row in results if row.get("predicted_cells")]
    summary = {
        "experiment": "Qwen text-to-coarse-location -> Skill -> SAM Round 1",
        "samples": len(results),
        "errors": sum("error" in row for row in results),
        "grid": args.grid,
        "box_expand": args.box_expand,
        "parse_rate": len(parsed) / max(len(results), 1),
        "point_hit_rate_valid": _mean(parsed, "point_hits_target"),
        "cell_contains_target_rate_valid": _mean(parsed, "cell_has_target"),
        "topk_contains_gt_reference_cell_rate_valid": _mean(parsed, "topk_contains_gt_reference_cell"),
        "topk_cell_contains_target_rate_valid": _mean(parsed, "topk_cell_contains_target"),
        "mean_cell_manhattan_error_valid": _mean(parsed, "cell_manhattan_error"),
        "ambiguous_same_class_rate": float(
            np.mean([row.get("same_class_instance_count", 0) > 1 for row in results])
        ),
        "baseline_point_center_r1_iou": _mean(results, "baseline_r1_iou"),
        "qwen_valid_only": {
            "single_point_iou": _mean(parsed, "qwen_single_point_iou"),
            "topk_point_iou": _mean(parsed, "qwen_topk_point_iou"),
            "topk_box_iou": _mean(parsed, "qwen_topk_box_iou"),
            "topk_point_box_iou": _mean(parsed, "qwen_topk_point_box_iou"),
        },
        "qwen_coverage_adjusted": {
            "single_point_iou": _mean(results, "qwen_single_point_iou", missing_as_zero=True),
            "topk_point_iou": _mean(results, "qwen_topk_point_iou", missing_as_zero=True),
            "topk_box_iou": _mean(results, "qwen_topk_box_iou", missing_as_zero=True),
            "topk_point_box_iou": _mean(results, "qwen_topk_point_box_iou", missing_as_zero=True),
        },
        "gt_derived_grid_reference": {
            "single_point_iou": _mean(results, "oracle_single_point_iou"),
            "topk_point_iou": _mean(results, "oracle_topk_point_iou"),
            "topk_box_iou": _mean(results, "oracle_topk_box_iou"),
            "topk_point_box_iou": _mean(results, "oracle_topk_point_box_iou"),
        },
        "predicted_cells": dict(
            Counter(cell for row in parsed for cell in row["predicted_cells"])
        ),
        "target_classes": dict(Counter(row["target_class"] for row in results)),
        "note": (
            "Qwen sees only the gridded RGB image and text instruction; CLIP, focus maps, "
            "and GT are not inference inputs. GT is used only for metrics and to choose a "
            "reference cell whose center is inside the target. That reference is not a SAM-IoU oracle. "
            "Top-K cells are converted to multiple positive points and a union box."
        ),
    }
    (args.output_dir / "rows.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in results),
        encoding="utf-8",
    )
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
