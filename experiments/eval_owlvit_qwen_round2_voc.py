"""Evaluate four OWL-ViT/Qwen Round-1 prompt variants followed by Round-2 repair.

This is deliberately a fresh two-round evaluation.  The Round-2 proposals are
rebuilt from each method's own Round-1 mask rather than reusing trajectory
candidates that were generated for a different initial prompt.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from qwen_owlvit_voc_round1 import (
    PROJECT_ROOT,
    detect_candidates,
    load_domain_image_and_target,
    load_domain_rows,
    load_models as load_grounding_models,
    qwen_select,
    render_candidates,
    target_text,
)
from train_eval_candidate_ranker_multidomain import Candidate, State, compute_iou
import train_eval_qwen_candidate_ranker as qwen_ranker


METHODS = ("point_center", "owlvit_top1_box", "owlvit_qwen_box", "owlvit_qwen_box_center")


@dataclass
class SampleState:
    image_id: str
    image_path: str
    gt_mask_path: str
    target_class: str
    instruction: str
    focus_path: str
    method: str
    r1_params: dict[str, Any]
    r1_iou: float
    r1_mask_path: str | None
    valid: bool


def _prompt_mask(predictor, image: np.ndarray, params: dict[str, Any]) -> np.ndarray | None:
    inputs: dict[str, Any] = {}
    if isinstance(params.get("box"), list) and len(params["box"]) == 4:
        inputs["box"] = np.asarray(params["box"], dtype=np.float32)
    points, labels = [], []
    point = params.get("point")
    if isinstance(point, list) and len(point) == 2:
        points.append(point)
        labels.append(1)
    for value in params.get("points", []):
        if isinstance(value, list) and len(value) == 2:
            points.append(value)
            labels.append(1)
    for value in params.get("negative_points", []):
        if isinstance(value, list) and len(value) == 2:
            points.append(value)
            labels.append(0)
    if points:
        inputs["point_coords"] = np.asarray(points, dtype=np.float32)
        inputs["point_labels"] = np.asarray(labels, dtype=np.int32)
    if not inputs:
        return None
    predictor.set_image(image)
    masks, scores, _ = predictor.predict(**inputs, multimask_output=True)
    predictor.reset_image()
    return masks[int(np.argmax(scores))].astype(np.float32)


def _mask_box(mask: np.ndarray, shape: tuple[int, int]) -> list[float] | None:
    ys, xs = np.nonzero(mask > 0.5)
    if len(xs) == 0:
        return None
    height, width = shape
    pad_x, pad_y = max(4, round(width * 0.03)), max(4, round(height * 0.03))
    return [
        float(max(0, xs.min() - pad_x)),
        float(max(0, ys.min() - pad_y)),
        float(min(width - 1, xs.max() + 1 + pad_x)),
        float(min(height - 1, ys.max() + 1 + pad_y)),
    ]


def _focus_point(focus: np.ndarray, mask: np.ndarray, want_inside: bool) -> tuple[float, float]:
    """Pick an interpretable proposal from focus and the current mask only."""
    from PIL import Image

    height, width = mask.shape
    resized = np.asarray(
        Image.fromarray(np.asarray(focus, dtype=np.float32)).resize(
            (width, height), resample=Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    )
    mask_bool = mask > 0.5
    valid = mask_bool if want_inside else ~mask_bool
    if not np.any(valid):
        y, x = height // 2, width // 2
    else:
        values = np.where(valid, resized if not want_inside else -resized, -np.inf)
        y, x = np.unravel_index(int(np.argmax(values)), values.shape)
    return float(x), float(y)


def _copy_params(params: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(params))


def make_candidates(params: dict[str, Any], mask: np.ndarray, focus: np.ndarray, grid: int) -> list[Candidate]:
    height, width = mask.shape
    candidates = [Candidate("keep", _copy_params(params), 0.0, 0.0, grid * grid // 2, "keep")]

    pos = _copy_params(params)
    pos.setdefault("points", [])
    if "point" in pos:
        pos["points"] = [pos.pop("point")] + list(pos["points"])
    px, py = _focus_point(focus, mask, want_inside=False)
    pos["points"].append([px, py])
    candidates.append(Candidate("add_pos_point", pos, 0.0, 0.0, int(py / max(height, 1) * grid) * grid + int(px / max(width, 1) * grid), "focus_outside"))

    neg = _copy_params(params)
    nx, ny = _focus_point(focus, mask, want_inside=True)
    neg.setdefault("negative_points", []).append([nx, ny])
    candidates.append(Candidate("add_neg_point", neg, 0.0, 0.0, int(ny / max(height, 1) * grid) * grid + int(nx / max(width, 1) * grid), "low_focus_inside"))

    box = _mask_box(mask, (height, width))
    if box is not None:
        candidates.append(Candidate("refine_box", {"box": box}, 0.0, 0.0, grid * grid // 2, "mask_box"))
    return candidates


def _focus_path(row: dict[str, Any], data_dir: Path) -> Path:
    tid = row["trajectory_id"]
    path = data_dir / "focus_maps" / f"{tid}.npy"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def stage_round1(args, rows: list[dict[str, Any]]) -> list[SampleState]:
    """Run all Round-1 prompt variants and persist masks before loading the ranker."""
    from segment_anything import SamPredictor, sam_model_registry

    out_dir = args.output_dir / "round1_masks"
    out_dir.mkdir(parents=True, exist_ok=True)
    owl, owl_processor, selector, selector_processor = load_grounding_models(args)
    sam = sam_model_registry["vit_b"](checkpoint=str(args.sam_checkpoint)).to(args.sam_device)
    predictor = SamPredictor(sam)
    states: list[SampleState] = []
    for index, row in enumerate(rows, start=1):
        image, gt, _ = load_domain_image_and_target(row, "voc")
        point_params = _copy_params(row["round1_step"]["prompt_params"])
        options: dict[str, dict[str, Any] | None] = {"point_center": point_params}
        boxes, _scores = detect_candidates(owl, owl_processor, image, target_text(row), args)
        selected = None
        if len(boxes):
            marked = render_candidates(image, boxes)
            selected, _response = qwen_select(
                selector, selector_processor, marked,
                row.get("instruction") or row.get("text_instruction") or target_text(row),
                len(boxes), args,
            )
            options["owlvit_top1_box"] = {"box": boxes[0].astype(float).tolist()}
            if selected is not None:
                qbox = boxes[selected].astype(float).tolist()
                options["owlvit_qwen_box"] = {"box": qbox}
                options["owlvit_qwen_box_center"] = {
                    "box": qbox,
                    "point": [(qbox[0] + qbox[2]) / 2, (qbox[1] + qbox[3]) / 2],
                }
        for method in args.methods:
            params = options.get(method)
            valid = params is not None
            mask = _prompt_mask(predictor, image, params) if valid else None
            mask_path = None
            r1_iou = 0.0
            if mask is not None:
                mask_path = out_dir / f"{index:05d}_{method}.npy"
                np.save(mask_path, mask.astype(np.float32))
                r1_iou = compute_iou(mask, gt)
            states.append(SampleState(
                image_id=str(row["image_id"]), image_path=str(row.get("image_path", "")),
                gt_mask_path=str(row.get("gt_mask_path", "")), target_class=str(row.get("target_class", "")),
                instruction=str(row.get("instruction") or row.get("text_instruction") or target_text(row)),
                focus_path=str(_focus_path(row, args.data_dir)), method=method,
                r1_params=params or {}, r1_iou=r1_iou,
                r1_mask_path=str(mask_path) if mask_path else None, valid=mask is not None,
            ))
        if index % 10 == 0:
            print(f"round1 {index}/{len(rows)}")
    del predictor, sam, selector, selector_processor, owl, owl_processor
    gc.collect()
    torch.cuda.empty_cache()
    return states


def rank_round2(args, samples: list[SampleState]) -> dict[tuple[str, str], tuple[dict[str, Any], list[float], list[dict[str, Any]]]]:
    model, head, processor = qwen_ranker.load_qwen_value_model(args, trainable=False)
    rank_states: list[State] = []
    key_order: list[tuple[str, str]] = []
    for sample in samples:
        if not sample.valid:
            continue
        mask = np.load(sample.r1_mask_path, mmap_mode="r")
        focus = np.load(sample.focus_path, mmap_mode="r")
        candidates = make_candidates(sample.r1_params, mask, focus, args.grid)
        state = State(sample.image_id, f"{sample.image_id}:{sample.method}", "voc", sample.method,
                      sample.image_path, sample.gt_mask_path, focus, mask, sample.r1_params,
                      sample.r1_iou, candidates)
        setattr(state, "instruction", sample.instruction)
        rank_states.append(state)
        key_order.append((sample.image_id, sample.method))
    scores = qwen_ranker.cache_scores(model, head, rank_states, processor, args)
    loaded_gate = json.loads(args.gate_path.read_text(encoding="utf-8")) if args.gate_path else None
    gates = loaded_gate.get("gain_gate", loaded_gate) if loaded_gate else {
        "add_pos_point": 0.0, "add_neg_point": 0.0, "refine_box": 0.0
    }
    choices = qwen_ranker.choices_from_scores(rank_states, scores, gates)
    result = {}
    for key, state, (choice, state_scores) in zip(key_order, rank_states, choices):
        result[key] = (
            state.candidates[choice].prompt_params,
            state_scores,
            [candidate.prompt_params for candidate in state.candidates],
        )
    del model, head, processor
    gc.collect()
    torch.cuda.empty_cache()
    return result


def stage_round2(args, samples: list[SampleState], choices) -> dict[str, Any]:
    from segment_anything import SamPredictor, sam_model_registry

    sam = sam_model_registry["vit_b"](checkpoint=str(args.sam_checkpoint)).to(args.sam_device)
    predictor = SamPredictor(sam)
    rows = []
    for index, sample in enumerate(samples, start=1):
        r2_iou = 0.0
        action = "unavailable"
        if sample.valid:
            params, scores, candidate_params = choices[(sample.image_id, sample.method)]
            image, gt, _ = load_domain_image_and_target(
                {
                    "image_id": sample.image_id,
                    "image_path": sample.image_path,
                    "gt_mask_path": sample.gt_mask_path,
                    "target_class": sample.target_class,
                },
                "voc",
            )
            r2_mask = _prompt_mask(predictor, image, params)
            r2_iou = sample.r1_iou if r2_mask is None else compute_iou(r2_mask, gt)
            # infer action from the submitted proposal for transparent reporting
            action = "refine_box" if set(params) == {"box"} else ("add_neg_point" if params.get("negative_points") else ("add_pos_point" if params.get("points") else "keep"))
            oracle_r2_iou = r2_iou
            if args.report_oracle:
                oracle_r2_iou = max(
                    sample.r1_iou if candidate == sample.r1_params else (
                        compute_iou(candidate_mask, gt) if (candidate_mask := _prompt_mask(predictor, image, candidate)) is not None else sample.r1_iou
                    )
                    for candidate in candidate_params
                )
        else:
            oracle_r2_iou = 0.0
        rows.append({**asdict(sample), "r2_iou": r2_iou, "delta_iou": r2_iou - sample.r1_iou,
                     "oracle_r2_iou": oracle_r2_iou, "oracle_delta_iou": oracle_r2_iou - sample.r1_iou,
                     "action": action})
        if index % 50 == 0:
            print(f"round2 {index}/{len(samples)}")
    summary = {}
    for method in args.methods:
        subset = [row for row in rows if row["method"] == method]
        summary[method] = {
            "n": len(subset), "valid_r1": int(sum(row["valid"] for row in subset)),
            "r1_iou": float(np.mean([row["r1_iou"] for row in subset])),
            "r2_iou": float(np.mean([row["r2_iou"] for row in subset])),
            "delta_iou": float(np.mean([row["delta_iou"] for row in subset])),
            "oracle_r2_iou": float(np.mean([row["oracle_r2_iou"] for row in subset])),
            "oracle_delta_iou": float(np.mean([row["oracle_delta_iou"] for row in subset])),
        }
    (args.output_dir / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("voc",), default="voc")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data/voc_two_round_full_2026-07-09")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grid", type=int, default=14)
    parser.add_argument("--panel-size", type=int, default=224)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHODS,
        default=list(METHODS),
    )
    parser.add_argument(
        "--target-selection-rule",
        choices=("none", "largest"),
        default="none",
    )
    parser.add_argument("--owlvit-path", type=Path, default=PROJECT_ROOT / "models/owlvit-base-patch32")
    parser.add_argument("--qwen-path", type=Path, default=PROJECT_ROOT / "models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--model-path", type=Path, default=PROJECT_ROOT / "models/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--lora-path", type=Path, required=True)
    parser.add_argument("--value-head-path", type=Path, required=True)
    parser.add_argument("--gate-path", type=Path, default=None)
    parser.add_argument("--sam-checkpoint", type=Path, default=PROJECT_ROOT / "models/sam_vit_b_01ec64.pth")
    parser.add_argument("--detector-device", default="cuda:1")
    parser.add_argument("--qwen-device", default="cuda:1")
    parser.add_argument("--sam-device", default="cuda:1")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--attn-implementation", default="eager")
    parser.add_argument("--min-pixels", type=int, default=224 * 224)
    parser.add_argument("--max-pixels", type=int, default=224 * 448)
    parser.add_argument("--max-candidates", type=int, default=4)
    parser.add_argument("--detector-threshold", type=float, default=0.05)
    parser.add_argument("--nms-iou", type=float, default=0.7)
    parser.add_argument("--eval-batch-states", type=int, default=1)
    parser.add_argument("--report-oracle", action="store_true")
    parser.add_argument("--value-hidden", type=int, default=256)
    parser.add_argument("--value-dropout", type=float, default=0.1)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=False)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_domain_rows(args)
    samples = stage_round1(args, rows)
    (args.output_dir / "round1_states.json").write_text(json.dumps([asdict(s) for s in samples], indent=2), encoding="utf-8")
    choices = rank_round2(args, samples)
    stage_round2(args, samples, choices)


if __name__ == "__main__":
    main()
