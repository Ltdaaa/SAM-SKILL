"""Train and evaluate a coarse-cell round2 controller.

This experiment avoids direct pixel coordinate regression.  A small CNN sees
the 14x14 focus map plus the downsampled Round1 mask and predicts:

  1. the correction action: keep / add_pos_point / add_neg_point / refine_box
  2. a coarse 14x14 cell where the correction should happen

At execution time, the coarse cell only gates a local search window.  The final
SAM point/box is still produced by deterministic geometry inside that window.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

ROUND2_ACTIONS = ("keep", "add_pos_point", "add_neg_point", "refine_box")
ACTION_TO_ID = {name: i for i, name in enumerate(ROUND2_ACTIONS)}
ID_TO_ACTION = {i: name for name, i in ACTION_TO_ID.items()}

R2_ACTION_MAP = {
    "keep_round1": "keep",
    "add_pos_point": "add_pos_point",
    "add_pos_points": "add_pos_point",
    "add_local_box": "add_pos_point",
    "add_pos_point_box": "add_pos_point",
    "add_neg_point": "add_neg_point",
    "add_neg_points": "add_neg_point",
    "tighten_box": "refine_box",
}


@dataclass
class Sample:
    img_id: str
    tid: str
    domain: str
    r1_variant: str
    focus: np.ndarray
    mask: np.ndarray
    r1_prompt_params: dict
    action: str
    cell: int
    best_delta: float
    r1_iou_recorded: float


def _resize_mask_to_focus(mask: np.ndarray, focus_shape: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    fh, fw = focus_shape
    if mask.shape == focus_shape:
        return (mask > 0.5).astype(np.float32)
    image = Image.fromarray((mask > 0.5).astype(np.uint8) * 255)
    image = image.resize((fw, fh), resample=Image.NEAREST)
    return (np.asarray(image) > 127).astype(np.float32)


def _resize_focus_to_image(focus_map: np.ndarray, image_shape: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    focus = np.asarray(focus_map, dtype=np.float32)
    mn, mx = float(focus.min()), float(focus.max())
    if mx > mn:
        focus = (focus - mn) / (mx - mn)
    h, w = image_shape[:2]
    image = Image.fromarray((focus * 255).astype(np.uint8))
    image = image.resize((w, h), resample=Image.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def _point_to_cell(point: tuple[float, float], image_shape: tuple[int, int], grid: int) -> int:
    x, y = point
    h, w = image_shape[:2]
    cx = int(np.clip(np.floor(float(x) / max(w, 1) * grid), 0, grid - 1))
    cy = int(np.clip(np.floor(float(y) / max(h, 1) * grid), 0, grid - 1))
    return cy * grid + cx


def _box_center_to_cell(box: tuple[float, float, float, float], image_shape: tuple[int, int], grid: int) -> int:
    x1, y1, x2, y2 = box
    return _point_to_cell(((x1 + x2) * 0.5, (y1 + y2) * 0.5), image_shape, grid)


def _cell_center(cell: int, image_shape: tuple[int, int], grid: int) -> tuple[float, float]:
    h, w = image_shape[:2]
    cy, cx = divmod(int(cell), grid)
    return ((cx + 0.5) * w / grid, (cy + 0.5) * h / grid)


def _cell_window_mask(cell: int, image_shape: tuple[int, int], grid: int, radius: int = 1) -> np.ndarray:
    h, w = image_shape[:2]
    cy, cx = divmod(int(cell), grid)
    y0_cell = max(0, cy - radius)
    y1_cell = min(grid, cy + radius + 1)
    x0_cell = max(0, cx - radius)
    x1_cell = min(grid, cx + radius + 1)

    y0 = int(np.floor(y0_cell * h / grid))
    y1 = int(np.ceil(y1_cell * h / grid))
    x0 = int(np.floor(x0_cell * w / grid))
    x1 = int(np.ceil(x1_cell * w / grid))
    out = np.zeros((h, w), dtype=bool)
    out[y0:y1, x0:x1] = True
    return out


def _extract_points(params: dict, key: str) -> list[tuple[float, float]]:
    raw = params.get(key)
    if raw is None:
        return []
    if key == "point" and isinstance(raw, list) and len(raw) == 2:
        return [(float(raw[0]), float(raw[1]))]
    if isinstance(raw, list):
        pts = []
        for item in raw:
            if isinstance(item, list) and len(item) == 2:
                pts.append((float(item[0]), float(item[1])))
        return pts
    return []


def _target_cell(best_traj: dict, action: str, image_shape: tuple[int, int], grid: int) -> int:
    if action == "keep":
        return grid * grid // 2

    r1 = best_traj["round1_step"]["prompt_params"]
    r2 = best_traj["round2_step"]["prompt_params"]

    if action == "add_pos_point":
        r1_pos = set(_extract_points(r1, "point") + _extract_points(r1, "points"))
        r2_pos = _extract_points(r2, "point") + _extract_points(r2, "points")
        new_pts = [pt for pt in r2_pos if pt not in r1_pos]
        if new_pts:
            return _point_to_cell(new_pts[0], image_shape, grid)
        box = r2.get("box")
        if isinstance(box, list) and len(box) == 4:
            return _box_center_to_cell(tuple(map(float, box)), image_shape, grid)

    if action == "add_neg_point":
        r1_neg = set(_extract_points(r1, "negative_points"))
        r2_neg = _extract_points(r2, "negative_points")
        new_pts = [pt for pt in r2_neg if pt not in r1_neg]
        if new_pts:
            return _point_to_cell(new_pts[0], image_shape, grid)

    if action == "refine_box":
        box = r2.get("box")
        if isinstance(box, list) and len(box) == 4:
            return _box_center_to_cell(tuple(map(float, box)), image_shape, grid)

    return _point_to_cell(_cell_center(grid * grid // 2, image_shape, grid), image_shape, grid)


def _action_maps(actions: tuple[str, ...]):
    action_to_id = {name: i for i, name in enumerate(actions)}
    id_to_action = {i: name for name, i in action_to_id.items()}
    return action_to_id, id_to_action


def _best_allowed_trajectory(trajectories: list[dict], allowed_actions: set[str]) -> tuple[dict, str, float]:
    candidates = []
    for traj in trajectories:
        delta = float(traj["final_outcome"]["delta_iou"])
        action = R2_ACTION_MAP.get(traj["round2_step"]["action_type"], "keep")
        if delta <= 1e-6:
            action = "keep"
        if action in allowed_actions:
            candidates.append((delta, action, traj))
    if not candidates:
        fallback = max(trajectories, key=lambda item: item["final_outcome"]["delta_iou"])
        return fallback, "keep", 0.0
    best_delta, best_action, best_traj = max(candidates, key=lambda item: item[0])
    if best_delta <= 1e-6:
        best_action = "keep"
    return best_traj, best_action, float(best_delta)


def load_samples(
    data_dir: Path,
    grid: int,
    max_samples: int | None = None,
    allowed_actions: tuple[str, ...] = ROUND2_ACTIONS,
) -> list[Sample]:
    traj_path = data_dir / "trajectories.jsonl"
    focus_dir = data_dir / "focus_maps"
    masks_dir = data_dir / "masks"

    rows = [json.loads(line) for line in open(traj_path)]
    focus_names = {path.name for path in focus_dir.glob("*.npy")}
    mask_names = {path.name for path in masks_dir.glob("*.npy")}
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["image_id"], row["round1_step"]["prompt_variant"])].append(row)

    samples: list[Sample] = []
    skipped = Counter()
    for (img_id, r1_variant), trajectories in groups.items():
        best_traj, action, best_delta = _best_allowed_trajectory(trajectories, set(allowed_actions))

        tid = trajectories[0]["trajectory_id"]
        fm_name = f"{tid}.npy"
        r1_name = f"{tid}__round1.npy"
        if fm_name not in focus_names:
            skipped["no_focus"] += 1
            continue
        if r1_name not in mask_names:
            skipped["no_mask"] += 1
            continue

        focus = np.load(focus_dir / fm_name).astype(np.float32)
        mask = np.load(masks_dir / r1_name).astype(np.float32)
        cell = _target_cell(best_traj, action, mask.shape[:2], grid)
        samples.append(
            Sample(
                img_id=img_id,
                tid=tid,
                domain=trajectories[0].get("dataset_name", "unknown"),
                r1_variant=r1_variant,
                focus=focus,
                mask=mask,
                r1_prompt_params=trajectories[0]["round1_step"]["prompt_params"],
                action=action,
                cell=cell,
                best_delta=best_delta,
                r1_iou_recorded=float(trajectories[0]["final_outcome"]["round1_iou"]),
            )
        )
        if max_samples is not None and len(samples) >= max_samples:
            break

    print(f"Loaded {len(samples)} samples (skipped={dict(skipped)})")
    return samples


def split_by_image(samples: list[Sample], seed: int = 42):
    img_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, sample in enumerate(samples):
        img_to_indices[sample.img_id].append(idx)

    unique_images = sorted(img_to_indices)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(unique_images)
    n = len(perm)
    train_imgs = set(perm[: int(n * 0.8)])
    val_imgs = set(perm[int(n * 0.8): int(n * 0.9)])
    test_imgs = set(perm[int(n * 0.9):])

    def collect(imgs: set[str]) -> list[Sample]:
        return [samples[idx] for img in imgs for idx in img_to_indices[img]]

    return collect(train_imgs), collect(val_imgs), collect(test_imgs)


class CoarseDataset:
    def __init__(self, samples: list[Sample], grid: int, actions: tuple[str, ...]):
        self.samples = samples
        self.grid = grid
        self.actions = actions
        self.action_to_id, _ = _action_maps(actions)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        import torch

        sample = self.samples[idx]
        focus = sample.focus.astype(np.float32)
        mn, mx = float(focus.min()), float(focus.max())
        if mx > mn:
            focus = (focus - mn) / (mx - mn)
        mask14 = _resize_mask_to_focus(sample.mask, focus.shape)
        high_outside = ((focus >= 0.5) & (mask14 < 0.5)).astype(np.float32)
        low_inside = ((focus <= 0.25) & (mask14 > 0.5)).astype(np.float32)
        x = np.stack([focus, mask14, high_outside, low_inside], axis=0)
        return {
            "x": torch.from_numpy(x),
            "action": torch.tensor(self.action_to_id[sample.action], dtype=torch.long),
            "cell": torch.tensor(sample.cell, dtype=torch.long),
            "cell_mask": torch.tensor(0 if sample.action == "keep" else 1, dtype=torch.float32),
        }


def make_model(grid: int, num_actions: int):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = nn.Sequential(
                nn.Conv2d(4, 32, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(32, 64, 3, padding=1),
                nn.ReLU(),
                nn.Conv2d(64, 64, 3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(64, 128),
                nn.ReLU(),
            )
            self.action_head = nn.Linear(128, num_actions)
            self.cell_head = nn.Linear(128, grid * grid)

        def forward(self, x):
            z = self.backbone(x)
            return self.action_head(z), self.cell_head(z)

    return Net()


def train_model(train_samples, val_samples, grid: int, actions: tuple[str, ...], args):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = make_model(grid, len(actions)).to(device)

    train_counts = Counter(sample.action for sample in train_samples)
    weights = []
    total = max(len(train_samples), 1)
    for action in actions:
        weights.append(total / max(train_counts.get(action, 0), 1))
    action_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    action_weights = action_weights / action_weights.mean()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    train_loader = DataLoader(CoarseDataset(train_samples, grid, actions), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(CoarseDataset(val_samples, grid, actions), batch_size=args.batch_size, shuffle=False)

    best_state = None
    best_val = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            x = batch["x"].to(device)
            action = batch["action"].to(device)
            cell = batch["cell"].to(device)
            cell_mask = batch["cell_mask"].to(device)
            action_logits, cell_logits = model(x)
            action_loss = F.cross_entropy(action_logits, action, weight=action_weights)
            cell_loss_all = F.cross_entropy(cell_logits, cell, reduction="none")
            cell_loss = (cell_loss_all * cell_mask).sum() / cell_mask.sum().clamp_min(1.0)
            loss = action_loss + args.cell_loss_weight * cell_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        val_metrics = predict_metrics(model, val_loader, device)
        score = val_metrics["action_acc"] + 0.25 * val_metrics["cell_acc_non_keep"]
        if score > best_val:
            best_val = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(
            f"epoch={epoch} loss={np.mean(losses):.4f} "
            f"val_action={val_metrics['action_acc']:.4f} "
            f"val_cell_non_keep={val_metrics['cell_acc_non_keep']:.4f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def predict_metrics(model, loader, device):
    import torch

    model.eval()
    total = 0
    action_ok = 0
    cell_total = 0
    cell_ok = 0
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            action = batch["action"].to(device)
            cell = batch["cell"].to(device)
            cell_mask = batch["cell_mask"].to(device)
            action_logits, cell_logits = model(x)
            pred_action = action_logits.argmax(dim=1)
            pred_cell = cell_logits.argmax(dim=1)
            total += int(action.numel())
            action_ok += int((pred_action == action).sum().item())
            keep_mask = cell_mask > 0.5
            cell_total += int(keep_mask.sum().item())
            if keep_mask.any():
                cell_ok += int((pred_cell[keep_mask] == cell[keep_mask]).sum().item())
    return {
        "action_acc": action_ok / max(total, 1),
        "cell_acc_non_keep": cell_ok / max(cell_total, 1),
    }


def predict_samples(model, samples: list[Sample], grid: int, actions: tuple[str, ...], device: str, batch_size: int):
    import torch
    from torch.utils.data import DataLoader

    torch_device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    _, id_to_action = _action_maps(actions)
    loader = DataLoader(CoarseDataset(samples, grid, actions), batch_size=batch_size, shuffle=False)
    model.eval()
    actions: list[str] = []
    cells: list[int] = []
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(torch_device)
            action_logits, cell_logits = model(x)
            actions.extend(id_to_action[int(v)] for v in action_logits.argmax(dim=1).cpu().numpy())
            cells.extend(int(v) for v in cell_logits.argmax(dim=1).cpu().numpy())
    return actions, cells


def reconstruct_prompt(prompt_params: dict):
    from instruction_focus_sam.prompt_skills import Prompt

    point = None
    points = None
    negative_points = None
    box = None
    if isinstance(prompt_params.get("point"), list) and len(prompt_params["point"]) == 2:
        point = tuple(map(float, prompt_params["point"]))
    if isinstance(prompt_params.get("points"), list):
        points = tuple(tuple(map(float, p)) for p in prompt_params["points"] if isinstance(p, list) and len(p) == 2)
    if isinstance(prompt_params.get("negative_points"), list):
        negative_points = tuple(tuple(map(float, p)) for p in prompt_params["negative_points"] if isinstance(p, list) and len(p) == 2)
    if isinstance(prompt_params.get("box"), list) and len(prompt_params["box"]) == 4:
        box = tuple(map(float, prompt_params["box"]))
    kind = "point"
    if box is not None and (point is not None or points):
        kind = "point_box"
    elif box is not None:
        kind = "box"
    return Prompt(kind=kind, point=point, points=points or None, negative_points=negative_points or None, box=box)


def _weighted_centroid(candidate: np.ndarray, weights: np.ndarray, fallback: tuple[float, float]) -> tuple[float, float]:
    ys, xs = np.nonzero(candidate)
    if ys.size == 0:
        return fallback
    ws = weights[ys, xs].astype(np.float64)
    if float(ws.sum()) <= 1e-8:
        return (float(xs.mean()), float(ys.mean()))
    return (float((xs * ws).sum() / ws.sum()), float((ys * ws).sum() / ws.sum()))


def _bbox_from_candidate(candidate: np.ndarray, image_shape: tuple[int, int], expand: float = 0.05):
    ys, xs = np.nonzero(candidate)
    h, w = image_shape[:2]
    if ys.size == 0:
        return (0.0, 0.0, float(w), float(h))
    x1, x2 = float(xs.min()), float(xs.max() + 1)
    y1, y2 = float(ys.min()), float(ys.max() + 1)
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    return (
        max(0.0, x1 - bw * expand),
        max(0.0, y1 - bh * expand),
        min(float(w), x2 + bw * expand),
        min(float(h), y2 + bh * expand),
    )


def build_coarse_prompt(action: str, cell: int, sample: Sample, image_shape: tuple[int, int], grid: int):
    from instruction_focus_sam.prompt_skills import Prompt

    base = reconstruct_prompt(sample.r1_prompt_params)
    if action == "keep":
        return base

    focus = _resize_focus_to_image(sample.focus, image_shape)
    mask = np.asarray(sample.mask > 0.5, dtype=bool)
    if mask.shape != image_shape[:2]:
        from PIL import Image

        img = Image.fromarray(mask.astype(np.uint8) * 255)
        img = img.resize((image_shape[1], image_shape[0]), resample=Image.NEAREST)
        mask = np.asarray(img) > 127

    local = _cell_window_mask(cell, image_shape, grid, radius=1)
    center = _cell_center(cell, image_shape, grid)
    high = focus >= 0.5
    low = focus <= 0.25

    if action == "add_pos_point":
        candidate = high & (~mask) & local
        if not candidate.any():
            candidate = high & (~mask)
        if not candidate.any():
            candidate = local & (~mask)
        point = _weighted_centroid(candidate, focus, center)
        pts = []
        if base.points:
            pts.extend(base.points)
        if base.point is not None:
            pts.append(base.point)
        pts.append(point)
        if base.box is not None:
            return Prompt(kind="point_box", points=tuple(pts), box=base.box)
        return Prompt(kind="point", points=tuple(pts))

    if action == "add_neg_point":
        candidate = low & mask & local
        if not candidate.any():
            candidate = mask & local
        if not candidate.any():
            candidate = low & mask
        point = _weighted_centroid(candidate, 1.0 - focus, center)
        pts = []
        if base.points:
            pts.extend(base.points)
        if base.point is not None:
            pts.append(base.point)
        neg = list(base.negative_points or ())
        neg.append(point)
        if base.box is not None:
            return Prompt(
                kind="point_box",
                points=tuple(pts) if pts else None,
                negative_points=tuple(neg),
                box=base.box,
            )
        return Prompt(kind="point", points=tuple(pts) if pts else None, negative_points=tuple(neg))

    if action == "refine_box":
        candidate = high & local
        if not candidate.any():
            candidate = high
        if not candidate.any():
            candidate = local
        return Prompt(kind="box", box=_bbox_from_candidate(candidate, image_shape))

    return base


def _neg_guard_pass(sample: Sample, min_low_inside: float, max_focus_ratio: float) -> bool:
    focus = sample.focus.astype(np.float32)
    mask14 = _resize_mask_to_focus(sample.mask, focus.shape) > 0.5
    mask_area = int(np.count_nonzero(mask14))
    if mask_area == 0:
        return False
    low_inside = int(np.count_nonzero((focus <= 0.25) & mask14)) / max(mask_area, 1)
    inside = float(np.mean(focus[mask14])) if mask14.any() else 0.0
    outside = float(np.mean(focus[~mask14])) if (~mask14).any() else 0.0
    ratio = inside / max(outside, 1e-8)
    return low_inside >= min_low_inside and ratio <= max_focus_ratio


def apply_execution_guards(
    samples: list[Sample],
    actions: list[str],
    cells: list[int],
    args,
    *,
    protect_refine: bool = True,
    protect_neg: bool = True,
) -> tuple[list[str], list[int]]:
    guarded_actions = list(actions)
    guarded_cells = list(cells)
    for idx, sample in enumerate(samples):
        action = guarded_actions[idx]
        if protect_refine and action == "refine_box":
            guarded_actions[idx] = "keep"
            guarded_cells[idx] = sample.cell
            continue
        if protect_neg and action == "add_neg_point":
            if not _neg_guard_pass(sample, args.neg_min_low_inside, args.neg_max_focus_ratio):
                guarded_actions[idx] = "keep"
                guarded_cells[idx] = sample.cell
    return guarded_actions, guarded_cells


def find_image_and_gt(sample: Sample):
    from PIL import Image

    if sample.domain != "kvasir":
        return None, None
    img_dir = Path("/datanas01/nas01/Student-home/2025M_ZhangYang/SKILL/data/Kvasir-SEG/images")
    gt_dir = Path("/datanas01/nas01/Student-home/2025M_ZhangYang/SKILL/data/Kvasir-SEG/masks")
    for ext in (".jpg", ".png", ".jpeg"):
        img_path = img_dir / f"{sample.img_id}{ext}"
        gt_path = gt_dir / f"{sample.img_id}{ext}"
        if img_path.exists() and gt_path.exists():
            image = np.array(Image.open(img_path).convert("RGB"))
            gt = np.asarray(Image.open(gt_path).convert("L"))
            return image, (gt > 127).astype(np.float32)
    return None, None


def run_sam(predictor, image: np.ndarray, prompt):
    sam_input = {}
    if prompt.box is not None:
        sam_input["box"] = np.array(prompt.box)
    points = []
    labels = []
    if prompt.point is not None:
        points.append(prompt.point)
        labels.append(1)
    if prompt.points is not None:
        points.extend(prompt.points)
        labels.extend([1] * len(prompt.points))
    if prompt.negative_points is not None:
        points.extend(prompt.negative_points)
        labels.extend([0] * len(prompt.negative_points))
    if points:
        sam_input["point_coords"] = np.asarray(points, dtype=np.float32)
        sam_input["point_labels"] = np.asarray(labels, dtype=np.int64)
    if not sam_input:
        return None
    predictor.set_image(image)
    masks, _, _ = predictor.predict(**sam_input, multimask_output=False)
    predictor.reset_image()
    return masks[0].astype(np.float32)


def compute_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    p = pred > 0.5
    g = gt > 0.5
    inter = int(np.count_nonzero(p & g))
    union = int(np.count_nonzero(p | g))
    return float(inter / max(union, 1))


def evaluate_sam(samples: list[Sample], pred_actions: list[str], pred_cells: list[int], grid: int, args, tag: str):
    from segment_anything import SamPredictor, sam_model_registry

    device = args.sam_device
    sam = sam_model_registry["vit_b"](checkpoint=str(args.sam_checkpoint))
    sam.to(device)
    predictor = SamPredictor(sam)

    rows = []
    stats = Counter()
    eval_samples = samples[: args.max_eval_samples] if args.max_eval_samples else samples
    for idx, (sample, action, cell) in enumerate(zip(eval_samples, pred_actions, pred_cells)):
        image, gt = find_image_and_gt(sample)
        if image is None:
            stats["no_image"] += 1
            continue
        r1_iou = compute_iou(sample.mask, gt)
        if action == "keep":
            corrected_iou = r1_iou
            delta = 0.0
        else:
            prompt = build_coarse_prompt(action, cell, sample, image.shape[:2], grid)
            try:
                mask = run_sam(predictor, image, prompt)
            except Exception as exc:
                stats["sam_error"] += 1
                if stats["sam_error"] <= 3:
                    print(f"{tag}: SAM error {sample.tid}: {exc}")
                mask = None
            if mask is None:
                corrected_iou = r1_iou
                delta = 0.0
            else:
                corrected_iou = compute_iou(mask, gt)
                delta = corrected_iou - r1_iou
        rows.append(
            {
                "tid": sample.tid,
                "true_action": sample.action,
                "pred_action": action,
                "true_cell": sample.cell,
                "pred_cell": int(cell),
                "r1_iou": r1_iou,
                "corrected_iou": corrected_iou,
                "delta_iou": delta,
                "oracle_delta": sample.best_delta,
            }
        )
        stats["total"] += 1
        stats["action_correct"] += int(action == sample.action)
        stats["cell_correct_non_keep"] += int(action != "keep" and int(cell) == int(sample.cell))
        stats["non_keep"] += int(action != "keep")
        stats["improved"] += int(delta > 0.001)
        stats["degraded"] += int(delta < -0.001)
        if (idx + 1) % 50 == 0:
            print_summary(rows, tag=f"{tag} {idx+1}/{len(eval_samples)}", compact=True)

    summary = print_summary(rows, tag=tag, compact=False)
    summary["stats"] = dict(stats)
    return summary, rows


def print_summary(rows: list[dict], tag: str, compact: bool):
    if not rows:
        print(f"{tag}: no rows")
        return {}
    deltas = np.asarray([r["delta_iou"] for r in rows], dtype=np.float32)
    r1 = np.asarray([r["r1_iou"] for r in rows], dtype=np.float32)
    corr = np.asarray([r["corrected_iou"] for r in rows], dtype=np.float32)
    oracle = np.asarray([r["oracle_delta"] for r in rows], dtype=np.float32)
    action_acc = np.mean([r["pred_action"] == r["true_action"] for r in rows])
    improved = np.mean(deltas > 0.001)
    degraded = np.mean(deltas < -0.001)
    summary = {
        "n": len(rows),
        "action_acc": float(action_acc),
        "r1_iou": float(r1.mean()),
        "corrected_iou": float(corr.mean()),
        "delta_iou": float(deltas.mean()),
        "oracle_delta": float(oracle.mean()),
        "improved": float(improved),
        "degraded": float(degraded),
    }
    print(
        f"{tag}: n={summary['n']} action={summary['action_acc']:.4f} "
        f"r1={summary['r1_iou']:.4f} corr={summary['corrected_iou']:.4f} "
        f"delta={summary['delta_iou']:.4f} oracle={summary['oracle_delta']:.4f} "
        f"improved={summary['improved']:.1%} degraded={summary['degraded']:.1%}"
    )
    if not compact:
        for action in ROUND2_ACTIONS:
            subset = [r for r in rows if r["pred_action"] == action]
            if subset:
                print_summary(subset, tag=f"  pred={action}", compact=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("/datanas01/nas01/Student-home/2025M_ZhangYang/SKILL/data/mixed_two_round_full_2026-06-10"))
    parser.add_argument("--sam-checkpoint", type=Path, default=Path("/datanas01/nas01/Student-home/2025M_ZhangYang/SKILL/models/sam_vit_b_01ec64.pth"))
    parser.add_argument("--output-dir", type=Path, default=Path("/datanas01/nas01/Student-home/2025M_ZhangYang/SKILL/outputs/coarse_cell_cnn"))
    parser.add_argument("--grid", type=int, default=14)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--cell-loss-weight", type=float, default=0.5)
    parser.add_argument("--actions", default="keep,add_pos_point,add_neg_point",
                        help="Comma-separated action set. Default disables refine_box.")
    parser.add_argument("--neg-min-low-inside", type=float, default=0.30)
    parser.add_argument("--neg-max-focus-ratio", type=float, default=1.20)
    parser.add_argument("--no-execution-guards", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sam-device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-load-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=500)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    active_actions = tuple(item.strip() for item in args.actions.split(",") if item.strip())
    if "keep" not in active_actions:
        active_actions = ("keep",) + active_actions
    invalid = [item for item in active_actions if item not in ROUND2_ACTIONS]
    if invalid:
        raise ValueError(f"invalid actions: {invalid}")
    print(f"active_actions={active_actions}")

    samples = load_samples(
        args.data_dir,
        grid=args.grid,
        max_samples=args.max_load_samples,
        allowed_actions=active_actions,
    )
    train_samples, val_samples, test_samples = split_by_image(samples, seed=args.seed)
    print(f"split train/val/test: {len(train_samples)}/{len(val_samples)}/{len(test_samples)}")
    print(f"train actions: {dict(Counter(s.action for s in train_samples))}")
    print(f"test actions: {dict(Counter(s.action for s in test_samples))}")

    model = train_model(train_samples, val_samples, args.grid, active_actions, args)
    import torch

    model_path = args.output_dir / "coarse_cell_cnn.pt"
    torch.save(model.state_dict(), model_path)
    print(f"saved model: {model_path}")

    raw_pred_actions, raw_pred_cells = predict_samples(model, test_samples, args.grid, active_actions, args.device, args.batch_size)
    pred_actions, pred_cells = raw_pred_actions, raw_pred_cells
    oracle_actions = [s.action for s in test_samples]
    oracle_cells = [s.cell for s in test_samples]
    if not args.no_execution_guards:
        pred_actions, pred_cells = apply_execution_guards(test_samples, pred_actions, pred_cells, args)
        guarded_oracle_actions, guarded_oracle_cells = apply_execution_guards(test_samples, oracle_actions, oracle_cells, args)
    else:
        guarded_oracle_actions, guarded_oracle_cells = oracle_actions, oracle_cells

    summaries = {}
    rows_out = {}
    for tag, actions, cells in [
        ("cnn_action_cnn_cell", pred_actions, pred_cells),
        ("oracle_action_oracle_cell", oracle_actions, oracle_cells),
        ("guarded_oracle_action_oracle_cell", guarded_oracle_actions, guarded_oracle_cells),
        ("oracle_action_cnn_cell", oracle_actions, raw_pred_cells),
    ]:
        summary, rows = evaluate_sam(test_samples, actions, cells, args.grid, args, tag)
        summaries[tag] = summary
        rows_out[tag] = rows

    summary_path = args.output_dir / "summary.json"
    rows_path = args.output_dir / "rows.json"
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    rows_path.write_text(json.dumps(rows_out, indent=2), encoding="utf-8")
    print(f"wrote {summary_path}")
    print(f"wrote {rows_path}")


if __name__ == "__main__":
    main()
