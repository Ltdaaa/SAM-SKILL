"""Train Qwen2.5-VL to rank concrete SAM correction candidates by Delta IoU.

The Skill layer proposes correction prompts with concrete parameters. Qwen sees
the original image, focus map, current mask, and one candidate overlay, then a
small value head predicts that candidate's expected Delta IoU. The candidate
with the largest predicted gain is executed only when it beats the learned keep
gate. This avoids asking a language model to regress pixel coordinates.

The training objective is aligned with the final metric:
  1. Huber regression calibrates predicted Delta IoU.
  2. Pairwise ranking orders candidates by measured Delta IoU.
  3. A differentiable policy term maximizes expected achieved Delta IoU.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from train_eval_candidate_ranker_multidomain import (
        Candidate,
        State,
        evaluate_sam,
        find_image_and_gt,
        load_states_from_dirs,
        offline_group_summaries,
        offline_summary,
        split_by_image,
    )
except ImportError:
    from train_eval_candidate_ranker import (
        Candidate,
        State,
        evaluate_sam,
        find_image_and_gt,
        load_states_from_dirs,
        offline_group_summaries,
        offline_summary,
        split_by_image,
    )


CORRECTION_ACTIONS = ("add_pos_point", "add_neg_point", "refine_box")

SYSTEM_PROMPT = """You are the decision brain of an automatic segmentation system.
The Skill layer has proposed one concrete correction candidate for the current
SAM mask. Inspect the original image, the instruction-conditioned focus map,
the cyan current-mask contour, and the proposed point or box.

Your job is to estimate whether executing this exact candidate will increase
IoU. Positive points should recover missing target regions, negative points
should remove included background, and a refined box should replace a badly
localized prompt. A separate value head reads your representation and predicts
the expected change in IoU, so reason about this exact candidate rather than
only naming an action."""


def _normalize_focus(focus: np.ndarray) -> np.ndarray:
    focus = np.asarray(focus, dtype=np.float32)
    lo, hi = float(focus.min()), float(focus.max())
    if hi > lo:
        focus = (focus - lo) / (hi - lo)
    return np.clip(focus, 0.0, 1.0)


def _resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    from PIL import Image

    image = Image.fromarray((np.asarray(mask) > 0.5).astype(np.uint8) * 255)
    image = image.resize((size, size), resample=Image.Resampling.NEAREST)
    return np.asarray(image) > 127


def _mask_boundary(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    eroded = mask.copy()
    if mask.shape[0] > 2 and mask.shape[1] > 2:
        core = mask[1:-1, 1:-1]
        eroded[1:-1, 1:-1] = (
            core
            & mask[:-2, 1:-1]
            & mask[2:, 1:-1]
            & mask[1:-1, :-2]
            & mask[1:-1, 2:]
        )
    return mask & ~eroded


def _hot_rgb(focus: np.ndarray, size: int) -> np.ndarray:
    from PIL import Image

    focus = _normalize_focus(focus)
    image = Image.fromarray((focus * 255).astype(np.uint8))
    image = image.resize((size, size), resample=Image.Resampling.BILINEAR)
    value = np.asarray(image, dtype=np.float32) / 255.0
    red = np.clip(3.0 * value, 0.0, 1.0)
    green = np.clip(3.0 * value - 1.0, 0.0, 1.0)
    blue = np.clip(3.0 * value - 2.0, 0.0, 1.0)
    return (np.stack([red, green, blue], axis=-1) * 255).astype(np.uint8)


def _focus_fallback_rgb(focus: np.ndarray, size: int) -> np.ndarray:
    hot = _hot_rgb(focus, size)
    gray = np.mean(hot, axis=-1, keepdims=True).astype(np.uint8)
    return np.repeat(gray, 3, axis=-1)


def _resize_rgb(image: np.ndarray, size: int) -> np.ndarray:
    from PIL import Image

    return np.asarray(
        Image.fromarray(np.asarray(image, dtype=np.uint8)).resize(
            (size, size), resample=Image.Resampling.BILINEAR
        )
    )


def _extract_points(params: dict, key: str) -> list[tuple[float, float]]:
    raw = params.get(key)
    if raw is None:
        return []
    if key == "point" and isinstance(raw, list) and len(raw) == 2:
        return [(float(raw[0]), float(raw[1]))]
    if not isinstance(raw, list):
        return []
    return [
        (float(item[0]), float(item[1]))
        for item in raw
        if isinstance(item, list) and len(item) == 2
    ]


def _new_points(state: State, cand: Candidate) -> list[tuple[float, float]]:
    if cand.action == "add_neg_point":
        key = "negative_points"
        old = set(_extract_points(state.r1_prompt_params, key))
        return [point for point in _extract_points(cand.prompt_params, key) if point not in old]
    old = set(
        _extract_points(state.r1_prompt_params, "point")
        + _extract_points(state.r1_prompt_params, "points")
    )
    current = _extract_points(cand.prompt_params, "point") + _extract_points(
        cand.prompt_params, "points"
    )
    return [point for point in current if point not in old]


def _fallback_point(cand: Candidate, grid: int, image_shape: tuple[int, int]) -> tuple[float, float]:
    height, width = image_shape
    row, col = divmod(int(cand.cell), grid)
    return ((col + 0.5) / grid * width, (row + 0.5) / grid * height)


def _draw_candidate(
    canvas: Any,
    cand: Candidate,
    state: State,
    grid: int,
    panel_size: int,
    image_shape: tuple[int, int],
) -> None:
    from PIL import ImageDraw

    draw = ImageDraw.Draw(canvas)
    height, width = image_shape

    def map_point(point: tuple[float, float], offset: int) -> tuple[int, int]:
        x, y = point
        return (
            offset + int(np.clip(x / max(width, 1) * panel_size, 0, panel_size - 1)),
            int(np.clip(y / max(height, 1) * panel_size, 0, panel_size - 1)),
        )

    offsets = (0, panel_size + 2)
    if cand.action in ("add_pos_point", "add_neg_point"):
        points = _new_points(state, cand)
        if not points:
            points = [_fallback_point(cand, grid, image_shape)]
        color = (60, 255, 70) if cand.action == "add_pos_point" else (255, 60, 220)
        for point in points[:3]:
            for offset in offsets:
                x, y = map_point(point, offset)
                radius = max(5, panel_size // 28)
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=3)
                if cand.action == "add_pos_point":
                    draw.line((x - radius, y, x + radius, y), fill=color, width=3)
                    draw.line((x, y - radius, x, y + radius), fill=color, width=3)
                else:
                    draw.line((x - radius, y - radius, x + radius, y + radius), fill=color, width=3)
                    draw.line((x - radius, y + radius, x + radius, y - radius), fill=color, width=3)
    elif cand.action == "refine_box":
        box = cand.prompt_params.get("box")
        if isinstance(box, list) and len(box) == 4:
            for offset in offsets:
                x1, y1 = map_point((float(box[0]), float(box[1])), offset)
                x2, y2 = map_point((float(box[2]), float(box[3])), offset)
                draw.rectangle((x1, y1, x2, y2), outline=(255, 225, 40), width=3)


def _render_state_base(state: State, panel_size: int):
    """Read and render state imagery once before adding candidate overlays."""
    from PIL import Image

    image, _gt = find_image_and_gt(state)
    if image is None:
        left = _focus_fallback_rgb(state.focus, panel_size)
        image_shape = tuple(map(int, state.mask.shape[:2]))
    else:
        left = _resize_rgb(image, panel_size).copy()
        image_shape = tuple(map(int, image.shape[:2]))
    right = _hot_rgb(state.focus, panel_size).copy()

    boundary = _mask_boundary(_resize_mask(state.mask, panel_size))
    for panel in (left, right):
        panel[boundary] = np.asarray([0, 255, 255], dtype=np.uint8)

    divider = np.full((panel_size, 2, 3), 235, dtype=np.uint8)
    board = np.concatenate([left, divider, right], axis=1)
    return Image.fromarray(board), image_shape


def render_candidate_board(state: State, cand: Candidate, grid: int, panel_size: int):
    """Render original RGB and focus map with current mask and candidate overlay."""
    canvas, image_shape = _render_state_base(state, panel_size)
    _draw_candidate(canvas, cand, state, grid, panel_size, image_shape)
    return canvas


def _mask_features(mask: np.ndarray, focus: np.ndarray) -> dict[str, float]:
    from PIL import Image

    focus = _normalize_focus(focus)
    height, width = focus.shape
    if mask.shape != focus.shape:
        image = Image.fromarray((mask > 0.5).astype(np.uint8) * 255)
        image = image.resize((width, height), resample=Image.Resampling.NEAREST)
        mask = np.asarray(image) > 127
    else:
        mask = mask > 0.5
    area = float(mask.mean())
    inside = float(focus[mask].mean()) if np.any(mask) else 0.0
    outside = float(focus[~mask].mean()) if np.any(~mask) else 0.0
    return {
        "area_pct": area,
        "focus_inside": inside,
        "focus_outside": outside,
        "focus_ratio": inside / max(outside, 1e-6),
    }


def _candidate_description(state: State, cand: Candidate, grid: int) -> str:
    height, width = state.mask.shape[:2]
    if cand.action == "keep":
        return "keep the current mask unchanged"
    if cand.action in ("add_pos_point", "add_neg_point"):
        points = _new_points(state, cand)
        if not points:
            points = [_fallback_point(cand, grid, (height, width))]
        coords = ", ".join(
            f"({x / max(width, 1):.3f}, {y / max(height, 1):.3f})" for x, y in points[:3]
        )
        point_kind = "positive" if cand.action == "add_pos_point" else "negative"
        return f"add {point_kind} point(s) at normalized coordinates {coords}"
    box = cand.prompt_params.get("box")
    if isinstance(box, list) and len(box) == 4:
        normalized = (
            float(box[0]) / max(width, 1),
            float(box[1]) / max(height, 1),
            float(box[2]) / max(width, 1),
            float(box[3]) / max(height, 1),
        )
        return "replace the prompt with normalized box " + str(tuple(round(v, 3) for v in normalized))
    return f"execute {cand.action} near focus-grid cell {cand.cell}"


def build_user_prompt(
    state: State,
    cand: Candidate,
    grid: int,
    features: dict[str, float] | None = None,
    target_selection_rule: str = "none",
) -> str:
    features = features or _mask_features(state.mask, state.focus)
    instruction = getattr(state, "instruction", "") or "segment the instructed target"
    rule_text = ""
    if target_selection_rule == "largest":
        rule_text = (
            "Target-selection rule: if multiple instances match, the target is "
            "the largest visible same-class instance. Do not assume the current "
            "box or mask selected the correct instance.\n"
        )
    return (
        f"Segmentation instruction: {instruction}\n"
        f"{rule_text}"
        f"Domain: {state.domain}\n"
        f"Round-1 prompt variant: {state.r1_variant}\n"
        f"Current mask area: {features['area_pct']:.4f}\n"
        f"Mean focus inside mask: {features['focus_inside']:.4f}\n"
        f"Mean focus outside mask: {features['focus_outside']:.4f}\n"
        f"Inside/outside focus ratio: {features['focus_ratio']:.4f}\n"
        f"Candidate action: {cand.action}\n"
        f"Concrete proposal: {_candidate_description(state, cand, grid)}\n\n"
        "The left panel is the original image and the right panel is the focus map. "
        "Cyan is the current mask boundary; green plus is a positive point, magenta X "
        "is a negative point, and yellow is a refined box. Estimate the expected Delta IoU."
    )


def attach_instructions(states: list[State], data_dirs: list[Path]) -> None:
    """Attach text instructions without changing the shared candidate State class."""
    exact: dict[tuple[str, str, str], str] = {}
    fallback: dict[tuple[str, str], str] = {}
    for data_dir in data_dirs:
        with open(data_dir / "trajectories.jsonl", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                image_id = row["image_id"]
                variant = row["round1_step"]["prompt_variant"]
                instruction = row.get("instruction") or row.get("text_instruction") or ""
                domain = row.get("dataset_name", "unknown")
                exact.setdefault((domain, image_id, variant), instruction)
                fallback.setdefault((image_id, variant), instruction)
    for state in states:
        instruction = exact.get(
            (state.domain, state.img_id, state.r1_variant),
            fallback.get((state.img_id, state.r1_variant), ""),
        )
        setattr(state, "instruction", instruction)


def _state_key(state: State) -> str:
    return f"{state.domain}::{state.img_id}::{state.r1_variant}::{state.tid}"


def _split_states(states: list[State], args):
    """Use a persisted image-level split when available."""
    manifest_path = args.split_manifest or (args.output_dir / "split_manifest.json")
    by_key = {_state_key(state): state for state in states}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        try:
            splits = tuple(
                [[by_key[key] for key in manifest[name]] for name in ("train", "val", "test")]
            )
        except KeyError as exc:
            raise RuntimeError(f"split manifest is incompatible with loaded data: {exc}") from exc
        if sum(len(part) for part in splits) != len(states):
            raise RuntimeError("split manifest does not cover exactly the loaded states")
        print(f"Loaded persisted split manifest: {manifest_path}")
        return splits

    if args.stratified_domain_split:
        train_states, val_states, test_states = split_by_domain_and_image(states, args.seed)
    else:
        train_states, val_states, test_states = split_by_image(states, args.seed)
    manifest = {
        "seed": args.seed,
        "train": [_state_key(state) for state in train_states],
        "val": [_state_key(state) for state in val_states],
        "test": [_state_key(state) for state in test_states],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote split manifest: {manifest_path}")
    return train_states, val_states, test_states


def split_by_domain_and_image(states: list[State], seed: int):
    grouped: dict[str, list[State]] = defaultdict(list)
    for state in states:
        grouped[state.domain].append(state)

    train_states: list[State] = []
    val_states: list[State] = []
    test_states: list[State] = []
    for domain in sorted(grouped):
        domain_train, domain_val, domain_test = split_by_image(grouped[domain], seed)
        train_states.extend(domain_train)
        val_states.extend(domain_val)
        test_states.extend(domain_test)
        print(
            f"domain_split {domain}: "
            f"{len(domain_train)}/{len(domain_val)}/{len(domain_test)}"
        )
    return train_states, val_states, test_states


class StateDataset:
    def __init__(self, states: list[State]):
        self.states = states

    def __len__(self) -> int:
        return len(self.states)

    def __getitem__(self, index: int) -> State:
        return self.states[index]


@dataclass
class CollatedStates:
    model_inputs: dict[str, Any]
    targets: Any
    groups: list[tuple[int, int]]
    states: list[State]


class QwenStateCollator:
    def __init__(self, processor, grid: int, panel_size: int, target_selection_rule: str = "none"):
        self.processor = processor
        self.grid = grid
        self.panel_size = panel_size
        self.target_selection_rule = target_selection_rule

    def __call__(self, states: list[State]) -> CollatedStates:
        import torch

        texts = []
        images = []
        targets = []
        groups = []
        for state in states:
            start = len(targets)
            base_image, image_shape = _render_state_base(state, self.panel_size)
            features = _mask_features(state.mask, state.focus)
            for cand in state.candidates:
                image = base_image.copy()
                _draw_candidate(
                    image,
                    cand,
                    state,
                    self.grid,
                    self.panel_size,
                    image_shape,
                )
                user_prompt = build_user_prompt(
                    state,
                    cand,
                    self.grid,
                    features,
                    self.target_selection_rule,
                )
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image},
                            {"type": "text", "text": user_prompt},
                        ],
                    },
                ]
                texts.append(
                    self.processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                )
                images.append(image)
                targets.append(float(cand.delta_iou))
            groups.append((start, len(targets)))
        model_inputs = self.processor(
            text=texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )
        return CollatedStates(
            model_inputs=dict(model_inputs),
            targets=torch.tensor(targets, dtype=torch.float32),
            groups=groups,
            states=states,
        )


def _hidden_size(model) -> int:
    config = model.config
    text_config = getattr(config, "text_config", config)
    return int(text_config.hidden_size)


def load_qwen_value_model(args, trainable: bool):
    import torch
    import torch.nn as nn
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )
    processor.tokenizer.padding_side = "right"

    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        device_map=args.device,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
    )
    base_model.config.use_cache = False

    lora_state_path = getattr(args, "lora_state_path", None)
    if args.lora_path and lora_state_path is None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            base_model,
            str(args.lora_path),
            is_trainable=trainable,
        )
    else:
        from peft import (
            LoraConfig,
            TaskType,
            get_peft_model,
            set_peft_model_state_dict,
        )

        config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        model = get_peft_model(base_model, config)
        if lora_state_path is not None:
            if lora_state_path.suffix == ".safetensors":
                from safetensors.torch import load_file

                lora_state = load_file(str(lora_state_path), device="cpu")
            else:
                payload = torch.load(lora_state_path, map_location="cpu", weights_only=True)
                lora_state = payload.get("lora", payload)
            load_result = set_peft_model_state_dict(model, lora_state)
            print(
                f"Loaded exact LoRA state: {lora_state_path} "
                f"missing={len(load_result.missing_keys)} "
                f"unexpected={len(load_result.unexpected_keys)}"
            )

    if trainable:
        model.enable_input_require_grads()
        if args.gradient_checkpointing:
            model.gradient_checkpointing_enable()
        model.print_trainable_parameters()

    value_head = nn.Sequential(
        nn.LayerNorm(_hidden_size(model)),
        nn.Linear(_hidden_size(model), args.value_hidden),
        nn.GELU(),
        nn.Dropout(args.value_dropout),
        nn.Linear(args.value_hidden, 1),
    ).to(args.device, dtype=torch.float32)
    if args.value_head_path:
        checkpoint = torch.load(args.value_head_path, map_location="cpu", weights_only=True)
        value_head.load_state_dict(checkpoint["value_head"])
    return model, value_head, processor


def _move_model_inputs(model_inputs: dict[str, Any], device: str) -> dict[str, Any]:
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in model_inputs.items()
    }


def predict_values(model, value_head, model_inputs: dict[str, Any], device: str):
    import torch

    inputs = _move_model_inputs(model_inputs, device)
    outputs = model(
        **inputs,
        output_hidden_states=True,
        return_dict=True,
        use_cache=False,
    )
    hidden = outputs.hidden_states[-1]
    attention_mask = inputs["attention_mask"]
    last_index = attention_mask.long().sum(dim=1) - 1
    row_index = torch.arange(hidden.shape[0], device=hidden.device)
    pooled = hidden[row_index, last_index].float()
    return value_head(pooled).squeeze(-1)


def delta_iou_objective(scores, targets, groups, args):
    """Combine value calibration, ranking, and expected-utility maximization."""
    import torch
    import torch.nn.functional as F

    weighted_losses = []
    weights = []
    details = defaultdict(float)
    for start, end in groups:
        pred = scores[start:end]
        true = targets[start:end]
        value_loss = F.smooth_l1_loss(pred, true, beta=args.huber_beta)

        true_gap = true[:, None] - true[None, :]
        pred_gap = pred[:, None] - pred[None, :]
        pair_mask = torch.triu(torch.ones_like(true_gap, dtype=torch.bool), diagonal=1)
        pair_mask &= true_gap.abs() >= args.min_rank_gap
        if pair_mask.any():
            signed_margin = true_gap.sign() * pred_gap
            rank_loss = F.softplus(-signed_margin[pair_mask] / args.rank_temperature).mean()
        else:
            rank_loss = pred.sum() * 0.0

        policy = torch.softmax(pred / args.choice_temperature, dim=0)
        expected_delta = torch.sum(policy * true)
        policy_loss = -expected_delta

        oracle_index = torch.argmax(true).view(1)
        oracle_ce_loss = F.cross_entropy(
            (pred / args.oracle_temperature).view(1, -1), oracle_index
        )

        oracle_gain = torch.clamp(true.max(), min=0.0)
        weight = 1.0 + args.gain_weight * oracle_gain.detach()
        combined = (
            args.value_weight * value_loss
            + args.rank_weight * rank_loss
            + args.policy_weight * policy_loss
            + args.oracle_ce_weight * oracle_ce_loss
        )
        weighted_losses.append(combined * weight)
        weights.append(weight)
        details["value_loss"] += float(value_loss.detach().cpu())
        details["rank_loss"] += float(rank_loss.detach().cpu())
        details["soft_expected_delta"] += float(expected_delta.detach().cpu())
        details["oracle_ce_loss"] += float(oracle_ce_loss.detach().cpu())

    loss = torch.stack(weighted_losses).sum() / torch.stack(weights).sum().clamp_min(1e-6)
    count = max(len(groups), 1)
    return loss, {key: value / count for key, value in details.items()}


def _make_loader(states, processor, args, shuffle: bool, batch_states: int | None = None):
    from torch.utils.data import DataLoader

    collator = QwenStateCollator(
        processor,
        args.grid,
        args.panel_size,
        getattr(args, "target_selection_rule", "none"),
    )
    return DataLoader(
        StateDataset(states),
        batch_size=batch_states or args.batch_states,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collator,
    )


def cache_scores(model, value_head, states, processor, args) -> list[list[float]]:
    import torch

    loader = _make_loader(states, processor, args, shuffle=False, batch_states=args.eval_batch_states)
    model.eval()
    value_head.eval()
    all_scores = []
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            scores = predict_values(model, value_head, batch.model_inputs, args.device)
            scores = scores.detach().cpu().numpy()
            for start, end in batch.groups:
                all_scores.append([float(value) for value in scores[start:end]])
            if (batch_index + 1) % 50 == 0:
                print(f"  scored {len(all_scores)}/{len(states)} states")
    return all_scores


def _keep_index(state: State) -> int:
    return next((idx for idx, cand in enumerate(state.candidates) if cand.action == "keep"), 0)


def choose_with_gate(state: State, scores: list[float], gate: dict[str, float]) -> int:
    keep_index = _keep_index(state)
    keep_score = scores[keep_index]
    best_index = keep_index
    best_score = -math.inf
    for index, (cand, score) in enumerate(zip(state.candidates, scores)):
        if cand.action == "keep":
            continue
        advantage = score - keep_score
        if advantage > gate.get(cand.action, 0.0) and score > best_score:
            best_index = index
            best_score = score
    return best_index


def choices_from_scores(states, scores, gate):
    return [
        (choose_with_gate(state, state_scores, gate), state_scores)
        for state, state_scores in zip(states, scores)
    ]


def _gate_metrics(states, cached_scores, gate) -> tuple[float, float]:
    choices = choices_from_scores(states, cached_scores, gate)
    deltas = np.asarray(
        [state.candidates[index].delta_iou for state, (index, _scores) in zip(states, choices)],
        dtype=np.float32,
    )
    return float(deltas.mean()), float(np.mean(deltas < -0.001))


def tune_gain_gate(states, cached_scores, args) -> tuple[dict[str, float], dict[str, float]]:
    values = np.linspace(args.gate_min, args.gate_max, args.gate_steps)

    def is_better(metric, reference) -> bool:
        if metric[1] > args.max_gate_degraded_rate + 1e-12:
            return False
        if reference[1] > args.max_gate_degraded_rate + 1e-12:
            return True
        return metric[0] > reference[0] + 1e-9 or (
            abs(metric[0] - reference[0]) <= 1e-9 and metric[1] < reference[1]
        )

    best_scalar = None
    best_metric = (-math.inf, math.inf)
    for value in values:
        gate = {action: float(value) for action in CORRECTION_ACTIONS}
        metric = _gate_metrics(states, cached_scores, gate)
        if is_better(metric, best_metric):
            best_scalar = float(value)
            best_metric = metric

    gate = {action: float(best_scalar) for action in CORRECTION_ACTIONS}
    for _pass in range(args.action_gate_passes):
        for action in CORRECTION_ACTIONS:
            local_best_gate = gate.copy()
            local_best_metric = _gate_metrics(states, cached_scores, gate)
            for value in values:
                candidate_gate = gate.copy()
                candidate_gate[action] = float(value)
                metric = _gate_metrics(states, cached_scores, candidate_gate)
                if is_better(metric, local_best_metric):
                    local_best_gate = candidate_gate
                    local_best_metric = metric
            gate = local_best_gate

    action_metric = _gate_metrics(states, cached_scores, gate)
    scalar_gate = {action: float(best_scalar) for action in CORRECTION_ACTIONS}
    if is_better(best_metric, action_metric):
        gate = scalar_gate
        action_metric = best_metric
    print(
        f"gain_gate={gate} val_delta={action_metric[0]:.4f} "
        f"val_degraded={action_metric[1]:.1%} "
        f"max_degraded={args.max_gate_degraded_rate:.1%}"
    )
    return gate, {"offline_delta": action_metric[0], "degraded": action_metric[1]}


def _snapshot_trainable(model, value_head):
    from peft import get_peft_model_state_dict

    lora = {
        key: value.detach().cpu().clone()
        for key, value in get_peft_model_state_dict(model).items()
    }
    head = {key: value.detach().cpu().clone() for key, value in value_head.state_dict().items()}
    return lora, head


def _restore_trainable(model, value_head, snapshot) -> None:
    from peft import set_peft_model_state_dict

    lora, head = snapshot
    set_peft_model_state_dict(model, lora)
    value_head.load_state_dict(head)


def train_model(model, value_head, processor, train_states, val_states, args):
    import torch

    loader = _make_loader(train_states, processor, args, shuffle=True)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    parameters.extend(value_head.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)

    checkpoint_states = val_states[: args.max_checkpoint_val_states]
    best_snapshot = None
    best_metric = (-math.inf, math.inf)
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        value_head.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        details = defaultdict(list)
        for batch_index, batch in enumerate(loader, start=1):
            targets = batch.targets.to(args.device)
            scores = predict_values(model, value_head, batch.model_inputs, args.device)
            loss, batch_details = delta_iou_objective(scores, targets, batch.groups, args)
            (loss / args.grad_accum).backward()
            losses.append(float(loss.detach().cpu()))
            for key, value in batch_details.items():
                details[key].append(value)

            should_step = batch_index % args.grad_accum == 0 or batch_index == len(loader)
            if should_step:
                torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
            if batch_index % args.log_every == 0:
                print(
                    f"epoch={epoch} batch={batch_index}/{len(loader)} step={global_step} "
                    f"loss={np.mean(losses[-args.log_every:]):.5f}"
                )

        print(
            f"epoch={epoch} train_loss={np.mean(losses):.5f} "
            + " ".join(f"{key}={np.mean(value):.5f}" for key, value in details.items())
        )
        val_scores = cache_scores(model, value_head, checkpoint_states, processor, args)
        _gate, metric = tune_gain_gate(checkpoint_states, val_scores, args)
        epoch_metric = (metric["offline_delta"], metric["degraded"])
        if epoch_metric[0] > best_metric[0] + 1e-9 or (
            abs(epoch_metric[0] - best_metric[0]) <= 1e-9 and epoch_metric[1] < best_metric[1]
        ):
            best_metric = epoch_metric
            best_snapshot = _snapshot_trainable(model, value_head)
            print(f"  new best checkpoint: val_delta={best_metric[0]:.4f}")

        if args.save_every_epoch:
            model.save_pretrained(str(args.output_dir / f"lora_epoch_{epoch}"))
            torch.save(
                {"value_head": value_head.state_dict()},
                args.output_dir / f"value_head_epoch_{epoch}.pt",
            )

    if best_snapshot is not None:
        _restore_trainable(model, value_head, best_snapshot)
    return model, value_head, {"best_checkpoint_val_delta": best_metric[0]}


def verify_saved_checkpoint_roundtrip(
    model,
    value_head,
    processor,
    states,
    args,
    lora_state_path: Path,
    value_head_path: Path,
):
    """Compare in-memory and freshly reloaded candidate scores on identical states."""
    import gc
    import torch
    from peft import get_peft_model_state_dict

    before = cache_scores(model, value_head, states, processor, args)
    before_lora = {
        key: value.detach().float().cpu().clone()
        for key, value in get_peft_model_state_dict(model).items()
    }
    before_head = {
        key: value.detach().float().cpu().clone()
        for key, value in value_head.state_dict().items()
    }
    del model, value_head
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    old_lora_path = args.lora_path
    old_lora_state_path = getattr(args, "lora_state_path", None)
    old_value_head_path = args.value_head_path
    args.lora_path = None
    args.lora_state_path = lora_state_path
    args.value_head_path = value_head_path
    reloaded_model, reloaded_head, reloaded_processor = load_qwen_value_model(
        args, trainable=False
    )
    after = cache_scores(reloaded_model, reloaded_head, states, reloaded_processor, args)
    after_lora = {
        key: value.detach().float().cpu().clone()
        for key, value in get_peft_model_state_dict(reloaded_model).items()
    }
    after_head = {
        key: value.detach().float().cpu().clone()
        for key, value in reloaded_head.state_dict().items()
    }
    diffs = [
        abs(left - right)
        for left_group, right_group in zip(before, after)
        for left, right in zip(left_group, right_group)
    ]
    report = {
        "states": len(states),
        "scores": len(diffs),
        "max_abs_score_diff": float(max(diffs) if diffs else 0.0),
        "mean_abs_score_diff": float(np.mean(diffs) if diffs else 0.0),
        "max_abs_lora_weight_diff": float(
            max(
                (before_lora[key] - after_lora[key]).abs().max().item()
                for key in before_lora.keys() & after_lora.keys()
            )
            if before_lora.keys() & after_lora.keys()
            else 0.0
        ),
        "max_abs_value_head_weight_diff": float(
            max(
                (before_head[key] - after_head[key]).abs().max().item()
                for key in before_head.keys() & after_head.keys()
            )
            if before_head.keys() & after_head.keys()
            else 0.0
        ),
    }
    args.lora_path = old_lora_path
    args.lora_state_path = old_lora_state_path
    args.value_head_path = old_value_head_path
    return reloaded_model, reloaded_head, reloaded_processor, report


def _decision_rows(states, choices):
    rows = []
    for state, (index, scores) in zip(states, choices):
        cand = state.candidates[index]
        rows.append(
            {
                "image_id": state.img_id,
                "domain": state.domain,
                "variant": state.r1_variant,
                "action": cand.action,
                "candidate_index": index,
                "predicted_delta_iou": scores[index],
                "measured_delta_iou": cand.delta_iou,
                "oracle_delta_iou": max(candidate.delta_iou for candidate in state.candidates),
                "all_scores": scores,
            }
        )
    return rows


def _end_to_end_summary(success_summary: dict, total_images: int) -> dict:
    """Count detector failures as unchanged zero-IoU cases."""
    successful = int(success_summary.get("n", 0))
    scale = successful / max(total_images, 1)
    return {
        "n": total_images,
        "successful": successful,
        "detection_failures": max(0, total_images - successful),
        "r1_iou": float(success_summary.get("r1_iou", 0.0) * scale),
        "corrected_iou": float(success_summary.get("corrected_iou", 0.0) * scale),
        "delta_iou": float(success_summary.get("delta_iou", 0.0) * scale),
        "oracle_delta": float(success_summary.get("oracle_delta", 0.0) * scale),
        "improved": float(success_summary.get("improved", 0.0) * scale),
        "degraded": float(success_summary.get("degraded", 0.0) * scale),
        "actions": dict(success_summary.get("actions", {})),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(
            "/datanas01/nas01/Student-home/2025M_ZhangYang/SKILL/"
            "data/mixed_two_round_full_2026-06-10"
        ),
    )
    parser.add_argument("--data-dirs", type=Path, nargs="+", default=None)
    parser.add_argument(
        "--model-path",
        default=(
            "/datanas01/nas01/Student-home/2025M_ZhangYang/SKILL/"
            "models/Qwen2.5-VL-7B-Instruct"
        ),
    )
    parser.add_argument(
        "--sam-checkpoint",
        type=Path,
        default=Path(
            "/datanas01/nas01/Student-home/2025M_ZhangYang/SKILL/"
            "models/sam_vit_b_01ec64.pth"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "/datanas01/nas01/Student-home/2025M_ZhangYang/SKILL/"
            "outputs/qwen_candidate_ranker_multidomain_v1"
        ),
    )
    parser.add_argument("--lora-path", type=Path, default=None)
    parser.add_argument("--lora-state-path", type=Path, default=None)
    parser.add_argument("--value-head-path", type=Path, default=None)
    parser.add_argument("--gate-path", type=Path, default=None)
    parser.add_argument("--split-manifest", type=Path, default=None)
    parser.add_argument("--eval-only", action="store_true")

    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--sam-device", default="cuda:1")
    parser.add_argument(
        "--sam-multimask-output",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use SAM's highest-scoring mask, matching OWL-ViT Round-1 evaluation.",
    )
    parser.add_argument("--attn-implementation", default="eager")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--grid", type=int, default=14)
    parser.add_argument("--panel-size", type=int, default=224)
    parser.add_argument(
        "--target-selection-rule",
        choices=("none", "largest"),
        default="none",
    )
    parser.add_argument("--min-pixels", type=int, default=224 * 224)
    parser.add_argument("--max-pixels", type=int, default=224 * 448)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-load-states", type=int, default=None)
    parser.add_argument("--max-load-states-per-domain", type=int, default=None)
    parser.add_argument("--stratified-domain-split", action="store_true")

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-states", type=int, default=1)
    parser.add_argument("--eval-batch-states", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--value-hidden", type=int, default=256)
    parser.add_argument("--value-dropout", type=float, default=0.1)
    parser.add_argument("--huber-beta", type=float, default=0.05)
    parser.add_argument("--value-weight", type=float, default=1.0)
    parser.add_argument("--rank-weight", type=float, default=0.2)
    parser.add_argument("--policy-weight", type=float, default=0.5)
    parser.add_argument("--oracle-ce-weight", type=float, default=0.0)
    parser.add_argument("--gain-weight", type=float, default=4.0)
    parser.add_argument("--min-rank-gap", type=float, default=0.005)
    parser.add_argument("--rank-temperature", type=float, default=0.05)
    parser.add_argument("--choice-temperature", type=float, default=0.05)
    parser.add_argument("--oracle-temperature", type=float, default=0.10)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--max-checkpoint-val-states", type=int, default=300)
    parser.add_argument("--save-every-epoch", action="store_true")
    parser.add_argument("--verify-roundtrip", action="store_true")

    parser.add_argument("--gate-min", type=float, default=-0.05)
    parser.add_argument("--gate-max", type=float, default=0.20)
    parser.add_argument("--gate-steps", type=int, default=26)
    parser.add_argument("--action-gate-passes", type=int, default=2)
    parser.add_argument("--max-gate-degraded-rate", type=float, default=1.0)
    parser.add_argument("--skip-sam-eval", action="store_true")
    parser.add_argument("--max-eval-states", type=int, default=200)
    args = parser.parse_args()

    if args.eval_only and (
        (args.lora_path is None and args.lora_state_path is None)
        or args.value_head_path is None
    ):
        parser.error(
            "--eval-only requires --lora-path/--lora-state-path and --value-head-path"
        )

    import torch

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    data_dirs = args.data_dirs if args.data_dirs else [args.data_dir]
    if args.max_load_states_per_domain is not None:
        states = []
        for data_dir in data_dirs:
            states.extend(
                load_states_from_dirs([data_dir], args.grid, args.max_load_states_per_domain)
            )
        print(
            "Loaded balanced per-domain states: "
            f"{args.max_load_states_per_domain} cap from {[str(path) for path in data_dirs]}"
        )
    else:
        states = load_states_from_dirs(data_dirs, args.grid, args.max_load_states)
    attach_instructions(states, data_dirs)
    train_states, val_states, test_states = _split_states(states, args)
    print(f"split train/val/test: {len(train_states)}/{len(val_states)}/{len(test_states)}")
    print(f"domains: {dict(Counter(state.domain for state in states))}")

    model, value_head, processor = load_qwen_value_model(args, trainable=not args.eval_only)
    training_summary = {}
    if not args.eval_only:
        model, value_head, training_summary = train_model(
            model, value_head, processor, train_states, val_states, args
        )
        model.save_pretrained(str(args.output_dir / "best_lora"))
        from peft import get_peft_model_state_dict

        exact_lora_path = args.output_dir / "qwen_lora_state.pt"
        torch.save(
            {
                "lora": {
                    key: value.detach().cpu().clone()
                    for key, value in get_peft_model_state_dict(model).items()
                }
            },
            exact_lora_path,
        )
        torch.save(
            {
                "value_head": value_head.state_dict(),
                "base_model": args.model_path,
                "grid": args.grid,
                "panel_size": args.panel_size,
            },
            args.output_dir / "qwen_delta_value_head.pt",
        )
        if args.verify_roundtrip:
            model, value_head, processor, roundtrip = verify_saved_checkpoint_roundtrip(
                model,
                value_head,
                processor,
                val_states[: args.max_checkpoint_val_states],
                args,
                exact_lora_path,
                args.output_dir / "qwen_delta_value_head.pt",
            )
            (args.output_dir / "roundtrip_verification.json").write_text(
                json.dumps(roundtrip, indent=2), encoding="utf-8"
            )
            print(f"checkpoint roundtrip: {roundtrip}")

    print("Scoring full validation split and resolving execution gate...")
    val_scores = cache_scores(model, value_head, val_states, processor, args)
    gate_path = args.gate_path or (args.output_dir / "gate.json")
    if args.eval_only and gate_path.exists():
        gate_payload = json.loads(gate_path.read_text(encoding="utf-8"))
        gain_gate = {key: float(value) for key, value in gate_payload["gain_gate"].items()}
        val_metric = _gate_metrics(val_states, val_scores, gain_gate)
        gate_summary = {
            "offline_delta": val_metric[0],
            "degraded": val_metric[1],
            "source": str(gate_path),
        }
        print(f"Loaded persisted execution gate: {gate_path}")
    else:
        gain_gate, gate_summary = tune_gain_gate(val_states, val_scores, args)
        gate_payload = {
            "gain_gate": gain_gate,
            "validation": gate_summary,
            "source": "validation_split",
        }
        gate_path.parent.mkdir(parents=True, exist_ok=True)
        gate_path.write_text(json.dumps(gate_payload, indent=2), encoding="utf-8")
        print(f"Wrote execution gate: {gate_path}")

    print("Scoring test split...")
    test_scores = cache_scores(model, value_head, test_states, processor, args)
    choices = choices_from_scores(test_states, test_scores, gain_gate)
    oracle_choices = [
        (int(np.argmax([candidate.delta_iou for candidate in state.candidates])), [])
        for state in test_states
    ]

    summaries = {
        "method": "qwen_vl_candidate_delta_ranker",
        "objective": {
            "value_weight": args.value_weight,
            "rank_weight": args.rank_weight,
            "policy_weight": args.policy_weight,
            "oracle_ce_weight": args.oracle_ce_weight,
            "gain_weight": args.gain_weight,
        },
        "gain_gate": gain_gate,
        "gate_validation": gate_summary,
        "training": training_summary,
        "offline_qwen": offline_summary(test_states, choices, "offline_qwen"),
        "offline_qwen_groups": offline_group_summaries(test_states, choices, "offline_qwen"),
        "offline_oracle": offline_summary(test_states, oracle_choices, "offline_oracle"),
    }
    decisions = _decision_rows(test_states, choices)
    (args.output_dir / "test_decisions.json").write_text(
        json.dumps(decisions, indent=2), encoding="utf-8"
    )

    if not args.skip_sam_eval:
        sam_summary, sam_rows = evaluate_sam(test_states, choices, args, "sam_qwen_ranker")
        summaries["sam_qwen_ranker"] = sam_summary
        split_path = args.split_manifest or (args.output_dir / "split_manifest.json")
        split_payload = json.loads(split_path.read_text(encoding="utf-8"))
        test_total = int(split_payload.get("test_total_images", len(test_states)))
        end_to_end = _end_to_end_summary(sam_summary, test_total)
        summaries["sam_qwen_ranker_end_to_end"] = end_to_end
        print(
            "sam_qwen_ranker_end_to_end: "
            f"n={end_to_end['n']} successful={end_to_end['successful']} "
            f"failures={end_to_end['detection_failures']} "
            f"r1={end_to_end['r1_iou']:.4f} "
            f"corr={end_to_end['corrected_iou']:.4f} "
            f"delta={end_to_end['delta_iou']:.4f}"
        )
        (args.output_dir / "sam_rows_qwen.json").write_text(
            json.dumps(sam_rows, indent=2), encoding="utf-8"
        )

    (args.output_dir / "summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    print(f"wrote {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
