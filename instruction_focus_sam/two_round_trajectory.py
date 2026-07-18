from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw

from .focus import component_bbox, connected_components
from .oracle import mask_iou
from .prompt_skills import Prompt, expand_box
from .trajectory_dataset import compute_target_meta, dice_score, prompt_to_params


@dataclass(frozen=True)
class RoundStepRecord:
    step_index: int
    action_type: str
    prompt_variant: str
    prompt_params: dict[str, object]
    sam_mask_path: str
    iou: float
    dice: float
    mask_area_ratio: float


@dataclass(frozen=True)
class FeedbackRecord:
    feedback_type: str
    missing_area_ratio: float
    extra_area_ratio: float
    missing_component_count: int
    extra_component_count: int
    round1_error_summary: str


@dataclass(frozen=True)
class CorrectionPromptSpec:
    action_type: str
    prompt_variant: str
    prompt: Prompt


@dataclass(frozen=True)
class TwoRoundTrajectoryRecord:
    trajectory_id: str
    dataset_name: str
    image_id: str
    image_path: str
    gt_mask_path: str
    text_instruction: str
    text_template_type: str
    target_class: str
    focus_artifact: dict[str, object]
    target_meta: dict[str, float]
    round1_step: RoundStepRecord
    round2_step: RoundStepRecord
    feedback: dict[str, object]
    final_outcome: dict[str, object]


@dataclass(frozen=True)
class TwoRoundArtifacts:
    trajectory_id: str
    round1_mask_path: str
    round2_mask_path: str
    preview_path: str
    focus_map_path: str


def classify_feedback(*, missing_area_ratio: float, extra_area_ratio: float, epsilon: float = 0.02) -> FeedbackRecord:
    if missing_area_ratio <= epsilon and extra_area_ratio <= epsilon:
        feedback_type = "already_good"
    elif missing_area_ratio > epsilon and extra_area_ratio <= epsilon:
        feedback_type = "under_segmented"
    elif extra_area_ratio > epsilon and missing_area_ratio <= epsilon:
        feedback_type = "over_segmented"
    else:
        feedback_type = "mixed_error"
    return FeedbackRecord(
        feedback_type=feedback_type,
        missing_area_ratio=float(missing_area_ratio),
        extra_area_ratio=float(extra_area_ratio),
        missing_component_count=0,
        extra_component_count=0,
        round1_error_summary=feedback_type,
    )


def build_feedback_from_masks(
    *,
    predicted_mask: np.ndarray,
    gt_mask: np.ndarray,
    epsilon: float = 0.02,
) -> FeedbackRecord:
    pred = np.asarray(predicted_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)
    image_area = max(pred.shape[0] * pred.shape[1], 1)
    missing_mask = np.logical_and(gt, np.logical_not(pred))
    extra_mask = np.logical_and(pred, np.logical_not(gt))
    missing_components = connected_components(missing_mask)
    extra_components = connected_components(extra_mask)
    base = classify_feedback(
        missing_area_ratio=float(np.count_nonzero(missing_mask) / image_area),
        extra_area_ratio=float(np.count_nonzero(extra_mask) / image_area),
        epsilon=epsilon,
    )
    return replace(
        base,
        missing_component_count=len(missing_components),
        extra_component_count=len(extra_components),
        round1_error_summary=f"missing={len(missing_components)},extra={len(extra_components)}",
    )


def build_round_step_record(
    *,
    step_index: int,
    action_type: str,
    prompt_variant: str,
    prompt: Prompt,
    predicted_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> RoundStepRecord:
    mask = np.asarray(predicted_mask, dtype=bool)
    image_area = max(mask.shape[0] * mask.shape[1], 1)
    return RoundStepRecord(
        step_index=int(step_index),
        action_type=action_type,
        prompt_variant=prompt_variant,
        prompt_params=prompt_to_params(prompt),
        sam_mask_path="",
        iou=float(mask_iou(mask, gt_mask)),
        dice=float(dice_score(mask, gt_mask)),
        mask_area_ratio=float(np.count_nonzero(mask) / image_area),
    )


def summarize_two_round_outcome(round1_step: RoundStepRecord, round2_step: RoundStepRecord) -> dict[str, object]:
    delta_iou = float(round2_step.iou - round1_step.iou)
    if delta_iou > 1e-6:
        outcome_tag = "improved"
    elif delta_iou < -1e-6:
        outcome_tag = "degraded"
    else:
        outcome_tag = "unchanged"
    if round1_step.iou >= 0.85 and outcome_tag == "unchanged":
        outcome_tag = "round1_good_enough"
    return {
        "round1_iou": float(round1_step.iou),
        "round2_iou": float(round2_step.iou),
        "delta_iou": delta_iou,
        "round1_dice": float(round1_step.dice),
        "round2_dice": float(round2_step.dice),
        "improved": bool(delta_iou > 1e-6),
        "outcome_tag": outcome_tag,
    }


def build_round2_correction_specs(
    *,
    feedback_type: str,
    missing_mask: np.ndarray,
    extra_mask: np.ndarray,
    image_shape: tuple[int, int],
) -> list[CorrectionPromptSpec]:
    image_h, image_w = image_shape[:2]
    specs: list[CorrectionPromptSpec] = []
    positive_points: tuple[tuple[float, float], ...] = ()
    negative_points: tuple[tuple[float, float], ...] = ()
    if feedback_type in {"under_segmented", "mixed_error"}:
        for point in _representative_points(missing_mask, image_shape, max_points=2):
            specs.append(
                CorrectionPromptSpec(
                    action_type="add_pos_point",
                    prompt_variant=f"repair_missing_{len(specs)}",
                    prompt=Prompt(kind="point", point=point),
                )
            )
        points = tuple(_representative_points(missing_mask, image_shape, max_points=2))
        positive_points = points
        if len(points) >= 2:
            specs.append(
                CorrectionPromptSpec(
                    action_type="add_pos_points",
                    prompt_variant="repair_missing_multi",
                    prompt=Prompt(kind="point", points=points),
                )
            )
        local_box = _representative_box(missing_mask, image_shape)
        if local_box is not None:
            specs.append(
                CorrectionPromptSpec(
                    action_type="add_local_box",
                    prompt_variant="repair_missing_box",
                    prompt=Prompt(kind="box", box=local_box),
                )
            )
            if points:
                specs.append(
                    CorrectionPromptSpec(
                        action_type="add_pos_point_box",
                        prompt_variant="repair_missing_point_box",
                        prompt=Prompt(kind="point_box", point=points[0], box=local_box),
                    )
                )
    if feedback_type in {"over_segmented", "mixed_error"}:
        neg_points = tuple(_representative_points(extra_mask, image_shape, max_points=2))
        negative_points = neg_points
        if neg_points:
            specs.append(
                CorrectionPromptSpec(
                    action_type="add_neg_point",
                    prompt_variant="suppress_extra_point",
                    prompt=Prompt(kind="point", negative_points=(neg_points[0],)),
                )
            )
        if len(neg_points) >= 2:
            specs.append(
                CorrectionPromptSpec(
                    action_type="add_neg_points",
                    prompt_variant="suppress_extra_multi",
                    prompt=Prompt(kind="point", negative_points=neg_points),
                )
            )
        local_box = _representative_box(np.logical_not(extra_mask), image_shape, fallback_to_image=True)
        if local_box is not None:
            specs.append(
                CorrectionPromptSpec(
                    action_type="tighten_box",
                    prompt_variant="tighten_box",
                    prompt=Prompt(kind="box", box=local_box),
                )
            )
    if feedback_type == "mixed_error" and positive_points and negative_points:
        specs.append(
            CorrectionPromptSpec(
                action_type="add_pos_neg_points",
                prompt_variant="repair_missing_suppress_extra_multi",
                prompt=Prompt(
                    kind="point",
                    points=positive_points,
                    negative_points=negative_points,
                ),
            )
        )
    if feedback_type == "already_good":
        center = (float(image_w) / 2.0, float(image_h) / 2.0)
        specs.append(
            CorrectionPromptSpec(
                action_type="keep_round1",
                prompt_variant="keep_round1_center",
                prompt=Prompt(kind="point", point=center),
            )
        )
    return specs


class TwoRoundTrajectoryWriter:
    def __init__(self, out_dir: Path) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "focus_maps").mkdir(exist_ok=True)
        (self.out_dir / "masks").mkdir(exist_ok=True)
        (self.out_dir / "previews").mkdir(exist_ok=True)
        self._trajectories_path = self.out_dir / "trajectories.jsonl"

    def write_manifest(self, payload: dict[str, object]) -> None:
        (self.out_dir / "manifest.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def write_trajectory(
        self,
        *,
        trajectory: TwoRoundTrajectoryRecord,
        focus_map: np.ndarray,
        round1_prompt: Prompt,
        round1_mask: np.ndarray,
        round2_prompt: Prompt,
        round2_mask: np.ndarray,
        image: np.ndarray,
        gt_mask: np.ndarray,
        save_preview: bool = True,
    ) -> TwoRoundArtifacts:
        focus_map_rel = f"focus_maps/{trajectory.trajectory_id}.npy"
        round1_mask_rel = f"masks/{trajectory.trajectory_id}__round1.npy"
        round2_mask_rel = f"masks/{trajectory.trajectory_id}__round2.npy"
        preview_rel = f"previews/{trajectory.trajectory_id}.png" if save_preview else ""

        np.save(self.out_dir / focus_map_rel, np.asarray(focus_map, dtype=np.float32))
        np.save(self.out_dir / round1_mask_rel, np.asarray(round1_mask, dtype=bool))
        np.save(self.out_dir / round2_mask_rel, np.asarray(round2_mask, dtype=bool))
        if save_preview:
            save_two_round_preview(
                image=image,
                focus_map=focus_map,
                round1_prompt=round1_prompt,
                round2_prompt=round2_prompt,
                round1_mask=round1_mask,
                round2_mask=round2_mask,
                gt_mask=gt_mask,
                out_path=self.out_dir / preview_rel,
            )

        updated = replace(
            trajectory,
            focus_artifact={**trajectory.focus_artifact, "focus_map_path": focus_map_rel},
            round1_step=replace(trajectory.round1_step, sam_mask_path=round1_mask_rel),
            round2_step=replace(trajectory.round2_step, sam_mask_path=round2_mask_rel),
        )
        with self._trajectories_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(updated), ensure_ascii=False) + "\n")
        return TwoRoundArtifacts(
            trajectory_id=trajectory.trajectory_id,
            round1_mask_path=round1_mask_rel,
            round2_mask_path=round2_mask_rel,
            preview_path=preview_rel,
            focus_map_path=focus_map_rel,
        )

    def rebuild_summary(self) -> None:
        rows = load_trajectory_rows(self._trajectories_path)
        summary_rows = [
            {
                "trajectory_id": row.get("trajectory_id", ""),
                "dataset_name": row.get("dataset_name", ""),
                "image_id": row.get("image_id", ""),
                "target_class": row.get("target_class", ""),
                "text_instruction": row.get("text_instruction", ""),
                "round1_action_type": row.get("round1_step", {}).get("action_type", ""),
                "round2_action_type": row.get("round2_step", {}).get("action_type", ""),
                "feedback_type": row.get("feedback", {}).get("feedback_type", ""),
                "round1_iou": row.get("final_outcome", {}).get("round1_iou", ""),
                "round2_iou": row.get("final_outcome", {}).get("round2_iou", ""),
                "delta_iou": row.get("final_outcome", {}).get("delta_iou", ""),
                "outcome_tag": row.get("final_outcome", {}).get("outcome_tag", ""),
            }
            for row in rows
        ]
        summary_path = self.out_dir / "summary.csv"
        if not summary_rows:
            summary_path.write_text("", encoding="utf-8")
            return
        headers = list(summary_rows[0].keys())
        lines = [",".join(headers)]
        for row in summary_rows:
            lines.append(",".join(str(row.get(header, "")) for header in headers))
        summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_trajectory_rows(path: Path) -> list[dict[str, object]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    rows: list[dict[str, object]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_existing_trajectory_ids(out_dir: Path) -> set[str]:
    trajectories_path = Path(out_dir) / "trajectories.jsonl"
    return {
        str(row["trajectory_id"])
        for row in load_trajectory_rows(trajectories_path)
        if "trajectory_id" in row
    }


def merge_prompts(base_prompt: Prompt, correction_prompt: Prompt) -> Prompt:
    positive_points = list(base_prompt.points or ())
    if base_prompt.point is not None:
        positive_points.append(base_prompt.point)
    positive_points.extend(list(correction_prompt.points or ()))
    if correction_prompt.point is not None:
        positive_points.append(correction_prompt.point)

    negative_points = list(base_prompt.negative_points or ())
    negative_points.extend(list(correction_prompt.negative_points or ()))

    merged_box = correction_prompt.box if correction_prompt.box is not None else base_prompt.box

    point = positive_points[0] if positive_points else None
    points = tuple(positive_points[1:]) if len(positive_points) > 1 else None
    negative_tuple = tuple(negative_points) if negative_points else None

    if merged_box is not None and (point is not None or points is not None or negative_tuple is not None):
        kind = "point_box"
    elif merged_box is not None:
        kind = "box"
    else:
        kind = "point"
    return Prompt(
        kind=kind,
        point=point,
        points=points,
        negative_points=negative_tuple,
        box=merged_box,
    )


def save_two_round_preview(
    *,
    image: np.ndarray,
    focus_map: np.ndarray,
    round1_prompt: Prompt,
    round2_prompt: Prompt,
    round1_mask: np.ndarray,
    round2_mask: np.ndarray,
    gt_mask: np.ndarray,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panels = [
        _draw_prompt_panel(image, round1_prompt),
        _overlay_panel(image, round1_mask, (0, 255, 80)),
        _draw_prompt_panel(image, round2_prompt),
        _overlay_panel(image, round2_mask, (80, 180, 255)),
        _overlay_panel(_focus_panel(image, focus_map), gt_mask, (255, 80, 0)),
    ]
    canvas = np.concatenate(panels, axis=1)
    Image.fromarray(canvas).save(out_path)


def _representative_points(mask: np.ndarray, image_shape: tuple[int, int], max_points: int) -> list[tuple[float, float]]:
    arr = np.asarray(mask, dtype=bool)
    image_h, image_w = image_shape[:2]
    components = sorted(connected_components(arr), key=len, reverse=True)[:max_points]
    points: list[tuple[float, float]] = []
    for component in components:
        ys = np.asarray([item[0] for item in component], dtype=np.float32)
        xs = np.asarray([item[1] for item in component], dtype=np.float32)
        if ys.size == 0:
            continue
        points.append(
            (
                min(max(float(xs.mean()), 0.0), max(float(image_w - 1), 0.0)),
                min(max(float(ys.mean()), 0.0), max(float(image_h - 1), 0.0)),
            )
        )
    return points


def _representative_box(
    mask: np.ndarray,
    image_shape: tuple[int, int],
    *,
    fallback_to_image: bool = False,
) -> tuple[float, float, float, float] | None:
    arr = np.asarray(mask, dtype=bool)
    image_h, image_w = image_shape[:2]
    components = sorted(connected_components(arr), key=len, reverse=True)
    if not components:
        if not fallback_to_image:
            return None
        return (0.0, 0.0, float(image_w), float(image_h))
    bbox = component_bbox(components[0])
    if bbox is None:
        return None
    y1, x1, y2, x2 = bbox
    raw = (float(x1), float(y1), float(x2 + 1), float(y2 + 1))
    return expand_box(raw, image_w=image_w, image_h=image_h, ratio=0.05)


def _focus_panel(image: np.ndarray, focus_map: np.ndarray) -> np.ndarray:
    base = np.asarray(image, dtype=np.float32)
    focus = np.asarray(focus_map, dtype=np.float32)
    focus = (focus - focus.min()) / max(float(focus.max() - focus.min()), 1e-6)
    focus_img = np.asarray(Image.fromarray((focus * 255).astype(np.uint8)).resize((image.shape[1], image.shape[0])))
    heat = np.zeros_like(base)
    heat[..., 0] = focus_img
    heat[..., 1] = 255 - np.abs(focus_img.astype(np.float32) - 128.0) * 2.0
    heat[..., 2] = 255 - focus_img
    return np.clip(base * 0.55 + heat * 0.45, 0, 255).astype(np.uint8)


def _draw_prompt_panel(image: np.ndarray, prompt: Prompt) -> np.ndarray:
    panel = Image.fromarray(np.asarray(image, dtype=np.uint8).copy())
    draw = ImageDraw.Draw(panel)
    if prompt.box is not None:
        x1, y1, x2, y2 = prompt.box
        draw.rectangle((x1, y1, x2, y2), outline=(255, 255, 0), width=2)
    for x, y in list(prompt.points or ()) + ([prompt.point] if prompt.point is not None else []):
        draw.line((x - 3, y - 3, x + 3, y + 3), fill=(0, 255, 255), width=2)
        draw.line((x - 3, y + 3, x + 3, y - 3), fill=(0, 255, 255), width=2)
    for x, y in prompt.negative_points or ():
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline=(255, 0, 0), width=2)
    return np.asarray(panel, dtype=np.uint8)


def _overlay_panel(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    base = np.asarray(image, dtype=np.float32).copy()
    mask_arr = np.asarray(mask, dtype=bool)
    overlay = np.asarray(color, dtype=np.float32)
    base[mask_arr] = base[mask_arr] * 0.45 + overlay * 0.55
    return np.clip(base, 0, 255).astype(np.uint8)
