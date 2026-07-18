from __future__ import annotations

from collections import defaultdict
import json
import random
from pathlib import Path
from typing import Iterable

import numpy as np

from .focus import focus_statistics
from .qwen_prompting import DEFAULT_QWEN_ACTION_SYSTEM_PROMPT, build_qwen_action_prompt
from .two_round_agent_features import build_round2_state_features


ROUND1_ACTIONS: tuple[str, ...] = ("point", "box", "point_box")
ROUND2_ACTIONS: tuple[str, ...] = (
    "keep", "add_pos_point", "add_neg_point", "add_pos_points",
    "add_neg_points", "add_pos_neg_points", "refine_box",
)
ROUND1_ACTION_GUIDANCE = {
    "point": "small compact target or very localized focus",
    "box": "large complete target with stable extent",
    "point_box": "fragmented or uncertain target that benefits from both point and box",
}
ROUND2_ACTION_GUIDANCE = {
    "keep": "current mask is already good enough",
    "add_pos_point": "mask is missing focused target region",
    "add_neg_point": "mask includes extra low-focus region that should be suppressed",
    "add_pos_points": "mask misses multiple focused target regions that need positive points",
    "add_neg_points": "mask includes multiple low-focus regions that need negative points",
    "add_pos_neg_points": "mask simultaneously misses focused regions and includes low-focus regions",
    "refine_box": "mask extent is unstable and needs a tighter focus-aligned box",
}


ROUND1_CANONICAL_VARIANTS: dict[str, str] = {
    "point_center": "point",
    "box_tight": "box",
    "point_box_center_tight": "point_box",
}


def map_round2_action_to_family(raw_action: str) -> str:
    action = str(raw_action)
    if action == "keep_round1":
        return "keep"
    if action in {"add_pos_point", "add_pos_points"}:
        return action
    if action in {"add_neg_point", "add_neg_points"}:
        return action
    if action in {"add_pos_neg_points", "add_mixed_points"}:
        return "add_pos_neg_points"
    if action in {"tighten_box", "add_local_box"}:
        return "refine_box"
    if action == "add_pos_point_box":
        return "refine_point_box"
    return action


def build_round1_supervision_rows(rows: Iterable[dict[str, object]]) -> list[dict[str, object]]:
    best_scores: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for row in rows:
        round1_step = _as_dict(row.get("round1_step"))
        prompt_variant = str(round1_step.get("prompt_variant", ""))
        action = ROUND1_CANONICAL_VARIANTS.get(prompt_variant)
        if action is None:
            continue
        state_key = (str(row.get("dataset_name", "")), str(row.get("image_id", "")))
        score = float(_as_dict(row.get("final_outcome")).get("round2_iou", 0.0))
        prev = best_scores[state_key].get(action)
        if prev is None or score > prev:
            best_scores[state_key][action] = score
    output: list[dict[str, object]] = []
    for (dataset_name, image_id), action_scores in sorted(best_scores.items()):
        if not action_scores:
            continue
        target_action = max(action_scores.items(), key=lambda item: item[1])[0]
        output.append(
            {
                "stage": "round1",
                "state_id": f"{dataset_name}::{image_id}",
                "dataset_name": dataset_name,
                "image_id": image_id,
                "target_action": target_action,
                "action_scores": dict(sorted(action_scores.items())),
            }
        )
    return output


def build_round2_supervision_rows(rows: Iterable[dict[str, object]]) -> list[dict[str, object]]:
    best_state_rows: dict[tuple[str, str, str], tuple[str, float]] = {}
    for row in rows:
        round1_step = _as_dict(row.get("round1_step"))
        prompt_variant = str(round1_step.get("prompt_variant", ""))
        if prompt_variant not in ROUND1_CANONICAL_VARIANTS:
            continue
        state_key = (
            str(row.get("dataset_name", "")),
            str(row.get("image_id", "")),
            prompt_variant,
        )
        target_action = map_round2_action_to_family(str(_as_dict(row.get("round2_step")).get("action_type", "")))
        score = float(_as_dict(row.get("final_outcome")).get("round2_iou", 0.0))
        prev = best_state_rows.get(state_key)
        if prev is None or score > prev[1]:
            best_state_rows[state_key] = (target_action, score)
    output: list[dict[str, object]] = []
    for (dataset_name, image_id, prompt_variant), (target_action, score) in sorted(best_state_rows.items()):
        output.append(
            {
                "stage": "round2",
                "state_id": f"{dataset_name}::{image_id}::{prompt_variant}",
                "dataset_name": dataset_name,
                "image_id": image_id,
                "round1_prompt_variant": prompt_variant,
                "round1_action": ROUND1_CANONICAL_VARIANTS[prompt_variant],
                "target_action": target_action,
                "target_score": score,
            }
        )
    return output


def _as_dict(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        return value
    return {}


def build_round1_prompt_text(instruction: str, features: dict[str, float]) -> str:
    return build_qwen_action_prompt(
        stage="round1",
        instruction=instruction,
        candidate_actions=ROUND1_ACTIONS,
        action_guidance=ROUND1_ACTION_GUIDANCE,
        features=features,
    )


def build_round2_prompt_text(
    instruction: str,
    round1_action: str,
    round1_prompt_variant: str,
    features: dict[str, float],
) -> str:
    return build_qwen_action_prompt(
        stage="round2",
        instruction=instruction,
        candidate_actions=ROUND2_ACTIONS,
        action_guidance=ROUND2_ACTION_GUIDANCE,
        features=features,
        history={
            "round1_action": round1_action,
            "round1_prompt_variant": round1_prompt_variant,
        },
    )


def format_action_response(action: str) -> str:
    return json.dumps({"action": str(action)}, ensure_ascii=False)


def export_two_round_sft_dataset(
    *,
    trajectory_dir: Path,
    out_dir: Path,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, object]:
    trajectory_dir = Path(trajectory_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = _load_trajectory_rows(trajectory_dir / "trajectories.jsonl")
    round1_rows = build_round1_supervision_rows(rows)
    round2_rows = build_round2_supervision_rows(rows)
    image_ref_rows = _build_image_reference_rows(rows)
    round2_ref_rows = _build_round2_reference_rows(rows)
    split_lookup = _build_group_split_lookup(
        group_ids=sorted({str(row["state_id"]) for row in round1_rows}),
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    split_examples: dict[str, list[dict[str, object]]] = {"train": [], "val": [], "test": []}

    for row in round1_rows:
        dataset_name = str(row["dataset_name"])
        image_id = str(row["image_id"])
        ref = image_ref_rows[(dataset_name, image_id)]
        focus_map = np.load(_resolve_artifact_path(trajectory_dir, str(_as_dict(ref.get("focus_artifact")).get("focus_map_path", ""))))
        features = {name: float(value) for name, value in focus_statistics(focus_map).items()}
        prompt_text = build_round1_prompt_text(str(ref.get("text_instruction", "")), features)
        example = {
            "split_group": str(row["state_id"]),
            "stage": "round1",
            "dataset_name": dataset_name,
            "image_id": image_id,
            "state_id": str(row["state_id"]),
            "instruction": str(ref.get("text_instruction", "")),
            "candidate_actions": list(ROUND1_ACTIONS),
            "target_action": str(row["target_action"]),
            "prompt_text": prompt_text,
            "response_text": format_action_response(str(row["target_action"])),
            "features": features,
            "messages": [
                {"role": "system", "content": DEFAULT_QWEN_ACTION_SYSTEM_PROMPT},
                {"role": "user", "content": prompt_text},
                {"role": "assistant", "content": format_action_response(str(row["target_action"]))},
            ],
        }
        split_examples[split_lookup[str(row["state_id"])]].append(example)

    for row in round2_rows:
        dataset_name = str(row["dataset_name"])
        image_id = str(row["image_id"])
        prompt_variant = str(row["round1_prompt_variant"])
        ref = round2_ref_rows[(dataset_name, image_id, prompt_variant)]
        focus_map = np.load(_resolve_artifact_path(trajectory_dir, str(_as_dict(ref.get("focus_artifact")).get("focus_map_path", ""))))
        round1_step = _as_dict(ref.get("round1_step"))
        round1_mask = np.load(_resolve_artifact_path(trajectory_dir, str(round1_step.get("sam_mask_path", ""))))
        features = build_round2_state_features(focus_map=focus_map, round1_mask=round1_mask)
        prompt_text = build_round2_prompt_text(
            str(ref.get("text_instruction", "")),
            str(row["round1_action"]),
            prompt_variant,
            features,
        )
        group_key = f"{dataset_name}::{image_id}"
        example = {
            "split_group": group_key,
            "stage": "round2",
            "dataset_name": dataset_name,
            "image_id": image_id,
            "state_id": str(row["state_id"]),
            "instruction": str(ref.get("text_instruction", "")),
            "round1_action": str(row["round1_action"]),
            "round1_prompt_variant": prompt_variant,
            "candidate_actions": list(ROUND2_ACTIONS),
            "target_action": str(row["target_action"]),
            "prompt_text": prompt_text,
            "response_text": format_action_response(str(row["target_action"])),
            "features": {name: float(value) for name, value in features.items()},
            "messages": [
                {"role": "system", "content": DEFAULT_QWEN_ACTION_SYSTEM_PROMPT},
                {"role": "user", "content": prompt_text},
                {"role": "assistant", "content": format_action_response(str(row["target_action"]))},
            ],
        }
        split_examples[split_lookup[group_key]].append(example)

    summary = {
        "trajectory_dir": str(trajectory_dir),
        "out_dir": str(out_dir),
        "round1_example_count": len(round1_rows),
        "round2_example_count": len(round2_rows),
        "splits": {},
    }
    for split_name, examples in split_examples.items():
        path = out_dir / f"{split_name}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for example in examples:
                handle.write(json.dumps(example, ensure_ascii=False) + "\n")
        summary["splits"][split_name] = len(examples)
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _load_trajectory_rows(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _build_image_reference_rows(rows: Iterable[dict[str, object]]) -> dict[tuple[str, str], dict[str, object]]:
    lookup: dict[tuple[str, str], dict[str, object]] = {}
    for row in rows:
        round1_step = _as_dict(row.get("round1_step"))
        prompt_variant = str(round1_step.get("prompt_variant", ""))
        if prompt_variant not in ROUND1_CANONICAL_VARIANTS:
            continue
        key = (str(row.get("dataset_name", "")), str(row.get("image_id", "")))
        lookup.setdefault(key, row)
    return lookup


def _build_round2_reference_rows(rows: Iterable[dict[str, object]]) -> dict[tuple[str, str, str], dict[str, object]]:
    lookup: dict[tuple[str, str, str], tuple[float, dict[str, object]]] = {}
    for row in rows:
        round1_step = _as_dict(row.get("round1_step"))
        prompt_variant = str(round1_step.get("prompt_variant", ""))
        if prompt_variant not in ROUND1_CANONICAL_VARIANTS:
            continue
        key = (str(row.get("dataset_name", "")), str(row.get("image_id", "")), prompt_variant)
        score = float(_as_dict(row.get("final_outcome")).get("round2_iou", 0.0))
        prev = lookup.get(key)
        if prev is None or score > prev[0]:
            lookup[key] = (score, row)
    return {key: value[1] for key, value in lookup.items()}


def _build_group_split_lookup(
    *,
    group_ids: list[str],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, str]:
    shuffled = list(group_ids)
    random.Random(seed).shuffle(shuffled)
    total = len(shuffled)
    test_count = int(round(total * float(test_ratio)))
    val_count = int(round(total * float(val_ratio)))
    train_count = max(total - val_count - test_count, 0)
    lookup: dict[str, str] = {}
    for index, group_id in enumerate(shuffled):
        if index < train_count:
            lookup[group_id] = "train"
        elif index < train_count + val_count:
            lookup[group_id] = "val"
        else:
            lookup[group_id] = "test"
    return lookup


def _resolve_artifact_path(root: Path, artifact_path: str) -> Path:
    path = Path(artifact_path)
    if path.is_absolute():
        return path
    return Path(root) / path
