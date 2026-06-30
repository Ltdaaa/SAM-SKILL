from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw

from .oracle import mask_iou
from .prompt_skills import Prompt


@dataclass(frozen=True)
class PromptTrialSpec:
    skill_type: str
    prompt_variant: str
    prompt_quality_tag: str
    prompt: Prompt


@dataclass(frozen=True)
class PromptTrialRecord:
    trial_id: str
    case_id: str
    skill_type: str
    prompt_variant: str
    prompt_quality_tag: str
    prompt_params: dict[str, object]
    sam_mask_path: str
    iou: float
    dice: float
    mask_area_ratio: float
    outcome_tag: str


@dataclass(frozen=True)
class TrajectoryCaseRecord:
    case_id: str
    image_id: str
    image_path: str
    gt_mask_path: str
    text_instruction: str
    text_template_type: str
    focus_artifact: dict[str, object]
    target_meta: dict[str, float]
    trial_ids: list[str]
    final_outcome: dict[str, object]


@dataclass(frozen=True)
class DatasetArtifacts:
    trial_id: str
    prompt: Prompt
    predicted_mask: np.ndarray
    focus_map_path: str = ""
    mask_paths: dict[str, str] | None = None
    preview_paths: dict[str, str] | None = None


def compute_target_meta(gt_mask: np.ndarray) -> dict[str, float]:
    mask = np.asarray(gt_mask, dtype=bool)
    height, width = mask.shape[:2]
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return {
            "gt_area_ratio": 0.0,
            "bbox_aspect_ratio": 0.0,
            "centroid_x": 0.0,
            "centroid_y": 0.0,
            "touches_border": 0.0,
            "component_count": 0.0,
        }
    y1 = int(ys.min())
    y2 = int(ys.max())
    x1 = int(xs.min())
    x2 = int(xs.max())
    box_w = float(max(1, x2 - x1 + 1))
    box_h = float(max(1, y2 - y1 + 1))
    touches_border = float(y1 == 0 or x1 == 0 or y2 == height - 1 or x2 == width - 1)
    return {
        "gt_area_ratio": float(mask.mean()),
        "bbox_aspect_ratio": float(box_w / box_h),
        "centroid_x": float(xs.mean()),
        "centroid_y": float(ys.mean()),
        "touches_border": touches_border,
        "component_count": float(_component_count(mask)),
    }


def generate_standard_prompt_specs(gt_mask: np.ndarray, image_shape: tuple[int, int]) -> list[PromptTrialSpec]:
    mask = np.asarray(gt_mask, dtype=bool)
    image_h, image_w = image_shape[:2]
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        raise ValueError("gt_mask must contain at least one positive pixel")

    y1 = int(ys.min())
    y2 = int(ys.max())
    x1 = int(xs.min())
    x2 = int(xs.max())
    box_w = max(1.0, float(x2 - x1 + 1))
    box_h = max(1.0, float(y2 - y1 + 1))
    cx = float(xs.mean())
    cy = float(ys.mean())

    center = (cx, cy)
    edge = (float(x1 + min(2, x2 - x1)), cy)
    inside_a = (float(x1 + box_w * 0.25), float(y1 + box_h * 0.25))
    inside_b = (float(x1 + box_w * 0.75), float(y1 + box_h * 0.75))
    near_offset = _clip_point((cx + box_w * 0.2, cy - box_h * 0.2), image_w, image_h)
    wrong_far = _choose_wrong_point(x1, y1, x2, y2, image_w, image_h)

    tight_box = (float(x1), float(y1), float(x2 + 1), float(y2 + 1))
    medium_box = _expand_box(tight_box, image_w, image_h, 0.15)
    large_box = _expand_box(tight_box, image_w, image_h, 0.35)
    shifted_box = _shift_box(tight_box, image_w, image_h, dx=box_w * 0.2, dy=box_h * 0.15)
    partial_box = (
        float(x1),
        float(y1),
        float(x1 + max(4.0, box_w * 0.55)),
        float(y1 + max(4.0, box_h * 0.55)),
    )
    wrong_box = _wrong_box(image_w, image_h, x1, y1, x2, y2)

    return [
        PromptTrialSpec("point", "point_center", "correct", Prompt(kind="point", point=center)),
        PromptTrialSpec("point", "point_edge", "correct", Prompt(kind="point", point=edge)),
        PromptTrialSpec("point", "point_random_inside", "correct", Prompt(kind="point", point=inside_a)),
        PromptTrialSpec("point", "point_near_offset", "near_correct", Prompt(kind="point", point=near_offset)),
        PromptTrialSpec("point", "point_wrong_far", "wrong", Prompt(kind="point", point=wrong_far)),
        PromptTrialSpec("point", "multi_point_inside", "correct", Prompt(kind="point", points=(inside_a, inside_b))),
        PromptTrialSpec("point", "multi_point_mixed", "wrong", Prompt(kind="point", points=(center, wrong_far))),
        PromptTrialSpec("box", "box_tight", "correct", Prompt(kind="box", box=tight_box)),
        PromptTrialSpec("box", "box_medium_expand", "near_correct", Prompt(kind="box", box=medium_box)),
        PromptTrialSpec("box", "box_large_expand", "near_correct", Prompt(kind="box", box=large_box)),
        PromptTrialSpec("box", "box_shifted", "near_correct", Prompt(kind="box", box=shifted_box)),
        PromptTrialSpec("box", "box_partial_cover", "wrong", Prompt(kind="box", box=partial_box)),
        PromptTrialSpec("box", "box_wrong", "wrong", Prompt(kind="box", box=wrong_box)),
        PromptTrialSpec("point_box", "point_box_center_tight", "correct", Prompt(kind="point_box", point=center, box=tight_box)),
        PromptTrialSpec("point_box", "point_box_center_medium", "near_correct", Prompt(kind="point_box", point=center, box=medium_box)),
        PromptTrialSpec("point_box", "point_box_edge_tight", "correct", Prompt(kind="point_box", point=edge, box=tight_box)),
        PromptTrialSpec("point_box", "point_box_wrong_point_tight", "wrong", Prompt(kind="point_box", point=wrong_far, box=tight_box)),
        PromptTrialSpec("point_box", "point_box_multi_medium", "near_correct", Prompt(kind="point_box", points=(inside_a, inside_b), box=medium_box)),
    ]


def summarize_case_outcome(trials: Iterable[PromptTrialRecord]) -> dict[str, object]:
    rows = list(trials)
    if not rows:
        raise ValueError("trials must not be empty")
    best = max(rows, key=lambda row: row.iou)
    worst = min(rows, key=lambda row: row.iou)
    return {
        "best_trial_id": best.trial_id,
        "worst_trial_id": worst.trial_id,
        "best_skill_type": best.skill_type,
        "successful_trials": [row.trial_id for row in rows if row.outcome_tag != "failure"],
        "failed_trials": [row.trial_id for row in rows if row.outcome_tag == "failure"],
        "oracle_iou": float(best.iou),
    }


def build_trial_record(
    *,
    case_id: str,
    spec: PromptTrialSpec,
    predicted_mask: np.ndarray,
    gt_mask: np.ndarray,
) -> PromptTrialRecord:
    mask = np.asarray(predicted_mask, dtype=bool)
    image_area = max(mask.shape[0] * mask.shape[1], 1)
    iou = mask_iou(mask, gt_mask)
    dice = dice_score(mask, gt_mask)
    area_ratio = float(mask.sum() / image_area)
    return PromptTrialRecord(
        trial_id=f"{case_id}__{spec.prompt_variant}",
        case_id=case_id,
        skill_type=spec.skill_type,
        prompt_variant=spec.prompt_variant,
        prompt_quality_tag=spec.prompt_quality_tag,
        prompt_params=prompt_to_params(spec.prompt),
        sam_mask_path="",
        iou=float(iou),
        dice=float(dice),
        mask_area_ratio=area_ratio,
        outcome_tag=bucket_iou(iou),
    )


def prompt_to_params(prompt: Prompt) -> dict[str, object]:
    payload: dict[str, object] = {}
    if prompt.point is not None:
        payload["point"] = [float(prompt.point[0]), float(prompt.point[1])]
    if prompt.points is not None:
        payload["points"] = [[float(x), float(y)] for x, y in prompt.points]
    if prompt.negative_points is not None:
        payload["negative_points"] = [[float(x), float(y)] for x, y in prompt.negative_points]
    if prompt.box is not None:
        payload["box"] = [float(value) for value in prompt.box]
    return payload


def dice_score(predicted: np.ndarray, target: np.ndarray) -> float:
    pred = np.asarray(predicted, dtype=bool)
    gt = np.asarray(target, dtype=bool)
    pred_sum = int(np.count_nonzero(pred))
    gt_sum = int(np.count_nonzero(gt))
    intersection = _count_mask_intersection(pred, gt, pred_sum=pred_sum, gt_sum=gt_sum)
    total = pred_sum + gt_sum
    if total == 0:
        return 1.0
    return float((2.0 * intersection) / total)


def bucket_iou(iou: float) -> str:
    score = float(iou)
    if score >= 0.85:
        return "best"
    if score >= 0.65:
        return "good"
    if score >= 0.35:
        return "acceptable"
    if score > 0.0:
        return "bad"
    return "failure"


class TrajectoryDatasetWriter:
    def __init__(self, out_dir: Path) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "focus_maps").mkdir(exist_ok=True)
        (self.out_dir / "masks").mkdir(exist_ok=True)
        (self.out_dir / "previews").mkdir(exist_ok=True)
        self._cases_path = self.out_dir / "cases.jsonl"
        self._trials_path = self.out_dir / "trials.jsonl"

    def write_manifest(self, payload: dict[str, object]) -> None:
        (self.out_dir / "manifest.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def write_case(
        self,
        *,
        case: TrajectoryCaseRecord,
        trials: list[PromptTrialRecord],
        focus_map: np.ndarray,
        trial_masks: dict[str, np.ndarray],
        preview_items: list[DatasetArtifacts],
        image: np.ndarray,
        gt_mask: np.ndarray,
    ) -> DatasetArtifacts:
        focus_map_rel = f"focus_maps/{case.case_id}.npy"
        np.save(self.out_dir / focus_map_rel, np.asarray(focus_map, dtype=np.float32))

        mask_paths: dict[str, str] = {}
        preview_paths: dict[str, str] = {}
        for trial_id, mask in trial_masks.items():
            rel = f"masks/{trial_id}.npy"
            np.save(self.out_dir / rel, np.asarray(mask, dtype=bool))
            mask_paths[trial_id] = rel

        for item in preview_items:
            rel = f"previews/{item.trial_id}.png"
            _save_preview_image(
                image=image,
                focus_map=focus_map,
                prompt=item.prompt,
                predicted_mask=item.predicted_mask,
                gt_mask=gt_mask,
                out_path=self.out_dir / rel,
            )
            preview_paths[item.trial_id] = rel

        updated_case = replace(case, focus_artifact={**case.focus_artifact, "focus_map_path": focus_map_rel})
        updated_trials = [replace(trial, sam_mask_path=mask_paths[trial.trial_id]) for trial in trials]

        self._append_jsonl(self._cases_path, asdict(updated_case))
        for trial in updated_trials:
            self._append_jsonl(self._trials_path, asdict(trial))

        return DatasetArtifacts(
            trial_id=preview_items[0].trial_id if preview_items else "",
            prompt=preview_items[0].prompt if preview_items else Prompt(kind="point"),
            predicted_mask=preview_items[0].predicted_mask if preview_items else np.zeros_like(gt_mask),
            focus_map_path=focus_map_rel,
            mask_paths=mask_paths,
            preview_paths=preview_paths,
        )

    def write_summary_rows(self, rows: list[dict[str, object]]) -> None:
        summary_path = self.out_dir / "summary.csv"
        if not rows:
            summary_path.write_text("", encoding="utf-8")
            return
        headers = list(rows[0].keys())
        lines = [",".join(headers)]
        for row in rows:
            values = [str(row.get(header, "")) for header in headers]
            lines.append(",".join(values))
        summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    @staticmethod
    def _append_jsonl(path: Path, payload: dict[str, object]) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def rebuild_summary_from_cases(self) -> None:
        rows: list[dict[str, object]] = []
        for case_row in load_jsonl_rows(self._cases_path):
            outcome = dict(case_row.get("final_outcome", {}))
            rows.append(
                {
                    "case_id": case_row.get("case_id", ""),
                    "image_id": case_row.get("image_id", ""),
                    "template_type": case_row.get("text_template_type", ""),
                    "best_trial_id": outcome.get("best_trial_id", ""),
                    "best_skill_type": outcome.get("best_skill_type", ""),
                    "oracle_iou": outcome.get("oracle_iou", ""),
                    "trial_count": len(case_row.get("trial_ids", [])),
                }
            )
        self.write_summary_rows(rows)


def load_jsonl_rows(path: Path) -> list[dict[str, object]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    rows: list[dict[str, object]] = []
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def load_existing_case_ids(out_dir: Path) -> set[str]:
    cases_path = Path(out_dir) / "cases.jsonl"
    return {
        str(row["case_id"])
        for row in load_jsonl_rows(cases_path)
        if "case_id" in row
    }


def _expand_box(box: tuple[float, float, float, float], image_w: int, image_h: int, ratio: float) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)
    dx = box_w * ratio
    dy = box_h * ratio
    return (
        max(0.0, x1 - dx),
        max(0.0, y1 - dy),
        min(float(image_w), x2 + dx),
        min(float(image_h), y2 + dy),
    )


def _shift_box(box: tuple[float, float, float, float], image_w: int, image_h: int, dx: float, dy: float) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    width = x2 - x1
    height = y2 - y1
    nx1 = min(max(0.0, x1 + dx), max(0.0, image_w - width))
    ny1 = min(max(0.0, y1 + dy), max(0.0, image_h - height))
    return (nx1, ny1, nx1 + width, ny1 + height)


def _wrong_box(image_w: int, image_h: int, x1: int, y1: int, x2: int, y2: int) -> tuple[float, float, float, float]:
    if x1 > image_w * 0.5 or y1 > image_h * 0.5:
        return (0.0, 0.0, max(8.0, image_w * 0.2), max(8.0, image_h * 0.2))
    return (
        max(0.0, image_w * 0.75),
        max(0.0, image_h * 0.75),
        float(image_w),
        float(image_h),
    )


def _choose_wrong_point(x1: int, y1: int, x2: int, y2: int, image_w: int, image_h: int) -> tuple[float, float]:
    candidates = [
        (5.0, 5.0),
        (float(image_w - 5), 5.0),
        (5.0, float(image_h - 5)),
        (float(image_w - 5), float(image_h - 5)),
    ]
    for point in candidates:
        x, y = point
        if not (x1 <= x <= x2 and y1 <= y <= y2):
            return point
    return (0.0, 0.0)


def _clip_point(point: tuple[float, float], image_w: int, image_h: int) -> tuple[float, float]:
    return (
        min(max(0.0, float(point[0])), max(0.0, float(image_w - 1))),
        min(max(0.0, float(point[1])), max(0.0, float(image_h - 1))),
    )


def _component_count(mask: np.ndarray) -> int:
    arr = np.asarray(mask, dtype=bool)
    scipy_count = _component_count_scipy(arr)
    if scipy_count is not None:
        return scipy_count
    visited = np.zeros_like(arr, dtype=bool)
    count = 0
    for y, x in zip(*np.nonzero(arr)):
        if visited[y, x]:
            continue
        count += 1
        queue = [(int(y), int(x))]
        visited[y, x] = True
        while queue:
            cy, cx = queue.pop()
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if ny < 0 or nx < 0 or ny >= arr.shape[0] or nx >= arr.shape[1]:
                    continue
                if visited[ny, nx] or not arr[ny, nx]:
                    continue
                visited[ny, nx] = True
                queue.append((ny, nx))
    return count


def _component_count_scipy(mask: np.ndarray) -> int | None:
    try:
        from scipy import ndimage
    except ImportError:
        return None
    structure = np.asarray(
        [
            [0, 1, 0],
            [1, 1, 1],
            [0, 1, 0],
        ],
        dtype=np.uint8,
    )
    _, count = ndimage.label(mask, structure=structure)
    return int(count)


def _count_mask_intersection(pred: np.ndarray, gt: np.ndarray, *, pred_sum: int, gt_sum: int) -> int:
    if pred_sum == 0 or gt_sum == 0:
        return 0
    if pred_sum <= gt_sum:
        return int(np.count_nonzero(gt[pred]))
    return int(np.count_nonzero(pred[gt]))


def _save_preview_image(
    *,
    image: np.ndarray,
    focus_map: np.ndarray,
    prompt: Prompt,
    predicted_mask: np.ndarray,
    gt_mask: np.ndarray,
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panels = [
        _draw_prompt_panel(image, prompt),
        _focus_panel(image, focus_map),
        _overlay_panel(image, predicted_mask, color=(0, 255, 80)),
        _overlay_panel(image, gt_mask, color=(255, 80, 0)),
    ]
    canvas = np.concatenate(panels, axis=1)
    Image.fromarray(canvas).save(out_path)


def _draw_prompt_panel(image: np.ndarray, prompt: Prompt) -> np.ndarray:
    panel = Image.fromarray(np.asarray(image, dtype=np.uint8).copy())
    draw = ImageDraw.Draw(panel)
    if prompt.box is not None:
        x1, y1, x2, y2 = prompt.box
        draw.rectangle((x1, y1, x2, y2), outline=(255, 255, 0), width=2)
    points = list(prompt.points or ())
    if prompt.point is not None:
        points.append(prompt.point)
    for x, y in points:
        draw.line((x - 3, y - 3, x + 3, y + 3), fill=(0, 255, 255), width=2)
        draw.line((x - 3, y + 3, x + 3, y - 3), fill=(0, 255, 255), width=2)
    return np.asarray(panel, dtype=np.uint8)


def _focus_panel(image: np.ndarray, focus_map: np.ndarray) -> np.ndarray:
    base = np.asarray(image, dtype=np.float32)
    focus = np.asarray(focus_map, dtype=np.float32)
    focus = (focus - focus.min()) / max(float(focus.max() - focus.min()), 1e-6)
    focus_img = np.asarray(Image.fromarray((focus * 255).astype(np.uint8)).resize((image.shape[1], image.shape[0])))
    heat = np.zeros_like(base)
    heat[..., 0] = focus_img
    heat[..., 1] = 255 - np.abs(focus_img.astype(np.float32) - 128.0) * 2.0
    heat[..., 2] = 255 - focus_img
    mixed = base * 0.55 + heat * 0.45
    return np.clip(mixed, 0, 255).astype(np.uint8)


def _overlay_panel(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    base = np.asarray(image, dtype=np.float32).copy()
    mask_arr = np.asarray(mask, dtype=bool)
    overlay = np.asarray(color, dtype=np.float32)
    base[mask_arr] = base[mask_arr] * 0.45 + overlay * 0.55
    return np.clip(base, 0, 255).astype(np.uint8)
