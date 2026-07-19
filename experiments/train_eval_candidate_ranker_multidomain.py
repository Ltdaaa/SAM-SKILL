"""Train and evaluate a candidate-value ranker for Round2 SAM correction.

Instead of predicting a single action class or pixel coordinates, this script
scores a small set of candidate Skill corrections.  Each candidate is already
represented in trajectories.jsonl with a measured delta IoU.  At inference time
the model chooses the candidate with the largest predicted gain, or keeps the
Round1 mask when the predicted gain is below a threshold.

This is intended as a diagnostic method-story experiment:
  Skill proposes interpretable candidate corrections.
  A lightweight visual judge predicts expected gain.
  SAM executes only candidates that pass the gain gate.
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
class Candidate:
    action: str
    prompt_params: dict
    delta_iou: float
    round2_iou: float
    cell: int
    source_action_type: str


@dataclass
class State:
    img_id: str
    tid: str
    domain: str
    r1_variant: str
    image_path: str
    gt_mask_path: str
    focus: np.ndarray
    mask: np.ndarray
    r1_prompt_params: dict
    r1_iou_recorded: float
    candidates: list[Candidate]
    target_class: str = ""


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


def _extract_points(params: dict, key: str) -> list[tuple[float, float]]:
    raw = params.get(key)
    if raw is None:
        return []
    if key == "point" and isinstance(raw, list) and len(raw) == 2:
        return [(float(raw[0]), float(raw[1]))]
    if isinstance(raw, list):
        out = []
        for item in raw:
            if isinstance(item, list) and len(item) == 2:
                out.append((float(item[0]), float(item[1])))
        return out
    return []


def _point_to_cell(point: tuple[float, float], image_shape: tuple[int, int], grid: int) -> int:
    x, y = point
    h, w = image_shape[:2]
    cx = int(np.clip(np.floor(float(x) / max(w, 1) * grid), 0, grid - 1))
    cy = int(np.clip(np.floor(float(y) / max(h, 1) * grid), 0, grid - 1))
    return cy * grid + cx


def _box_center_to_cell(box: tuple[float, float, float, float], image_shape: tuple[int, int], grid: int) -> int:
    x1, y1, x2, y2 = box
    return _point_to_cell(((x1 + x2) * 0.5, (y1 + y2) * 0.5), image_shape, grid)


def _candidate_cell(r1_params: dict, r2_params: dict, action: str, image_shape: tuple[int, int], grid: int) -> int:
    if action == "keep":
        return grid * grid // 2
    if action == "add_pos_point":
        r1_pos = set(_extract_points(r1_params, "point") + _extract_points(r1_params, "points"))
        r2_pos = _extract_points(r2_params, "point") + _extract_points(r2_params, "points")
        new_pts = [pt for pt in r2_pos if pt not in r1_pos]
        if new_pts:
            return _point_to_cell(new_pts[0], image_shape, grid)
    if action == "add_neg_point":
        r1_neg = set(_extract_points(r1_params, "negative_points"))
        r2_neg = _extract_points(r2_params, "negative_points")
        new_pts = [pt for pt in r2_neg if pt not in r1_neg]
        if new_pts:
            return _point_to_cell(new_pts[0], image_shape, grid)
    box = r2_params.get("box")
    if isinstance(box, list) and len(box) == 4:
        return _box_center_to_cell(tuple(map(float, box)), image_shape, grid)
    return grid * grid // 2


def _dedup_candidates(candidates: list[Candidate]) -> list[Candidate]:
    best: dict[tuple, Candidate] = {}
    for cand in candidates:
        key = (
            cand.action,
            cand.cell,
            json.dumps(cand.prompt_params, sort_keys=True),
        )
        old = best.get(key)
        if old is None or cand.delta_iou > old.delta_iou:
            best[key] = cand
    return list(best.values())


def load_states(data_dir: Path, grid: int, max_states: int | None = None) -> list[State]:
    traj_path = data_dir / "trajectories.jsonl"
    focus_dir = data_dir / "focus_maps"
    masks_dir = data_dir / "masks"
    focus_names = {path.name for path in focus_dir.glob("*.npy")}
    mask_names = {path.name for path in masks_dir.glob("*.npy")}

    rows = [json.loads(line) for line in open(traj_path)]
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["image_id"], row["round1_step"]["prompt_variant"])].append(row)

    states: list[State] = []
    skipped = Counter()
    for (img_id, r1_variant), trajectories in groups.items():
        base = trajectories[0]
        tid = base["trajectory_id"]
        fm_name = f"{tid}.npy"
        r1_name = f"{tid}__round1.npy"
        if fm_name not in focus_names:
            skipped["no_focus"] += 1
            continue
        if r1_name not in mask_names:
            skipped["no_mask"] += 1
            continue

        # Keep full-resolution arrays memory-mapped. The ISIC mask directory is
        # over 100 GiB; eager copies make multi-domain loading exhaust RAM.
        focus = np.load(focus_dir / fm_name, mmap_mode="r")
        mask = np.load(masks_dir / r1_name, mmap_mode="r")
        r1_params = base["round1_step"]["prompt_params"]
        candidates = [
            Candidate(
                action="keep",
                prompt_params=r1_params,
                delta_iou=0.0,
                round2_iou=float(base["final_outcome"]["round1_iou"]),
                cell=grid * grid // 2,
                source_action_type="keep_synthetic",
            )
        ]
        for traj in trajectories:
            r2 = traj["round2_step"]
            action = R2_ACTION_MAP.get(r2["action_type"], "keep")
            delta = float(traj["final_outcome"]["delta_iou"])
            candidates.append(
                Candidate(
                    action=action,
                    prompt_params=r2["prompt_params"],
                    delta_iou=delta,
                    round2_iou=float(traj["final_outcome"]["round2_iou"]),
                    cell=_candidate_cell(r1_params, r2["prompt_params"], action, mask.shape[:2], grid),
                    source_action_type=r2["action_type"],
                )
            )

        states.append(
            State(
                img_id=img_id,
                tid=tid,
                domain=base.get("dataset_name", "unknown"),
                r1_variant=r1_variant,
                image_path=base.get("image_path", ""),
                gt_mask_path=base.get("gt_mask_path", ""),
                focus=focus,
                mask=mask,
                r1_prompt_params=r1_params,
                r1_iou_recorded=float(base["final_outcome"]["round1_iou"]),
                candidates=_dedup_candidates(candidates),
                target_class=str(base.get("target_class", "")),
            )
        )
        if max_states is not None and len(states) >= max_states:
            break

    print(f"Loaded {len(states)} states (skipped={dict(skipped)})")
    print(f"Candidate count: {sum(len(s.candidates) for s in states)}")
    return states


def load_states_from_dirs(data_dirs: list[Path], grid: int, max_states: int | None = None) -> list[State]:
    states: list[State] = []
    remaining = max_states
    for data_dir in data_dirs:
        chunk = load_states(data_dir, grid, remaining)
        states.extend(chunk)
        if remaining is not None:
            remaining = max(0, remaining - len(chunk))
            if remaining == 0:
                break
    print(f"Loaded merged states: {len(states)} from {[str(p) for p in data_dirs]}")
    print(f"Merged domains: {dict(Counter(s.domain for s in states))}")
    return states


def load_states_from_dirs_balanced(
    data_dirs: list[Path], grid: int, max_states_per_domain: int
) -> list[State]:
    states: list[State] = []
    for data_dir in data_dirs:
        states.extend(load_states(data_dir, grid, max_states_per_domain))
    print(
        "Loaded balanced per-domain states: "
        f"{max_states_per_domain} cap from {[str(path) for path in data_dirs]}"
    )
    print(f"Merged domains: {dict(Counter(s.domain for s in states))}")
    return states


def split_by_image(states: list[State], seed: int = 42):
    img_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, state in enumerate(states):
        img_to_indices[f"{state.domain}::{state.img_id}"].append(idx)
    unique_images = sorted(img_to_indices)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(unique_images)
    n = len(perm)
    train_imgs = set(perm[: int(n * 0.8)])
    val_imgs = set(perm[int(n * 0.8): int(n * 0.9)])
    test_imgs = set(perm[int(n * 0.9):])

    def collect(imgs: set[str]) -> list[State]:
        # Set iteration order depends on PYTHONHASHSEED. Keep split ordering
        # stable so a saved checkpoint sees the same state sequence again.
        return [states[idx] for img in sorted(imgs) for idx in img_to_indices[img]]

    return collect(train_imgs), collect(val_imgs), collect(test_imgs)


def split_by_domain_and_image(states: list[State], seed: int = 42):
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


def _candidate_tensor(state: State, cand: Candidate, grid: int) -> np.ndarray:
    focus = state.focus.astype(np.float32)
    mn, mx = float(focus.min()), float(focus.max())
    if mx > mn:
        focus = (focus - mn) / (mx - mn)
    mask14 = _resize_mask_to_focus(state.mask, focus.shape)
    high_outside = ((focus >= 0.5) & (mask14 < 0.5)).astype(np.float32)
    low_inside = ((focus <= 0.25) & (mask14 > 0.5)).astype(np.float32)
    cell_map = np.zeros_like(focus, dtype=np.float32)
    if cand.action != "keep":
        cy, cx = divmod(int(cand.cell), grid)
        if cy < cell_map.shape[0] and cx < cell_map.shape[1]:
            cell_map[cy, cx] = 1.0
    action_planes = []
    action_id = ACTION_TO_ID[cand.action]
    for idx in range(len(ROUND2_ACTIONS)):
        action_planes.append(np.full_like(focus, 1.0 if idx == action_id else 0.0, dtype=np.float32))
    return np.stack([focus, mask14, high_outside, low_inside, cell_map, *action_planes], axis=0)


class CandidateDataset:
    def __init__(self, states: list[State], grid: int):
        self.items: list[tuple[State, Candidate]] = []
        self.grid = grid
        for state in states:
            for cand in state.candidates:
                self.items.append((state, cand))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        import torch

        state, cand = self.items[idx]
        return {
            "x": torch.from_numpy(_candidate_tensor(state, cand, self.grid)),
            "y": torch.tensor(float(cand.delta_iou), dtype=torch.float32),
        }


def make_model():
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(9, 32, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 64, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 64, 3, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(64, 128),
        nn.ReLU(),
        nn.Dropout(0.1),
        nn.Linear(128, 1),
    )


def train_model(train_states, val_states, grid: int, args):
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = make_model().to(device)
    train_loader = DataLoader(CandidateDataset(train_states, grid), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(CandidateDataset(val_states, grid), batch_size=args.batch_size, shuffle=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_state = None
    best_val = 1e9

    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            pred = model(x).squeeze(1)
            loss = F.smooth_l1_loss(pred, y, beta=args.huber_beta)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val_mae, val_corr = regression_metrics(model, val_loader, device)
        if val_mae < best_val:
            best_val = val_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"epoch={epoch} loss={np.mean(losses):.5f} val_mae={val_mae:.5f} val_corr={val_corr:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def regression_metrics(model, loader, device):
    import torch

    model.eval()
    preds = []
    trues = []
    with torch.no_grad():
        for batch in loader:
            pred = model(batch["x"].to(device)).squeeze(1).detach().cpu().numpy()
            preds.extend(pred.tolist())
            trues.extend(batch["y"].numpy().tolist())
    p = np.asarray(preds, dtype=np.float32)
    t = np.asarray(trues, dtype=np.float32)
    mae = float(np.mean(np.abs(p - t))) if len(t) else 0.0
    corr = float(np.corrcoef(p, t)[0, 1]) if len(t) > 2 and np.std(p) > 1e-8 and np.std(t) > 1e-8 else 0.0
    return mae, corr


def score_candidates(model, state: State, grid: int, device) -> list[float]:
    import torch

    xs = np.stack([_candidate_tensor(state, cand, grid) for cand in state.candidates], axis=0)
    with torch.no_grad():
        pred = model(torch.from_numpy(xs).to(device)).squeeze(1).detach().cpu().numpy()
    return [float(v) for v in pred]


def _keep_index(state: State) -> int:
    return next((i for i, cand in enumerate(state.candidates) if cand.action == "keep"), 0)


def _choose_with_scalar_threshold(state: State, scores: list[float], threshold: float) -> int:
    best_idx = int(np.argmax(scores))
    if scores[best_idx] <= threshold:
        return _keep_index(state)
    return best_idx


def _choose_with_action_thresholds(state: State, scores: list[float], thresholds: dict[str, float]) -> int:
    best_idx = _keep_index(state)
    best_score = -1e9
    for idx, (cand, score) in enumerate(zip(state.candidates, scores)):
        if cand.action == "keep":
            continue
        threshold = thresholds.get(cand.action, 0.0)
        if score > threshold and score > best_score:
            best_idx = idx
            best_score = score
    return best_idx


def choose_candidates(model, states: list[State], grid: int, gate, device: str):
    import torch

    torch_device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    model.eval()
    choices = []
    for state in states:
        scores = score_candidates(model, state, grid, torch_device)
        if isinstance(gate, dict):
            best_idx = _choose_with_action_thresholds(state, scores, gate)
        else:
            best_idx = _choose_with_scalar_threshold(state, scores, float(gate))
        choices.append((best_idx, scores))
    return choices


def offline_summary(states: list[State], choices, name: str):
    rows = []
    for state, (idx, scores) in zip(states, choices):
        cand = state.candidates[idx]
        rows.append({
            "delta": cand.delta_iou,
            "action": cand.action,
            "domain": state.domain,
            "variant": state.r1_variant,
            "oracle": max(c.delta_iou for c in state.candidates),
        })
    deltas = np.asarray([r["delta"] for r in rows], dtype=np.float32)
    oracle = np.asarray([r["oracle"] for r in rows], dtype=np.float32)
    actions = Counter(r["action"] for r in rows)
    print(
        f"{name}: n={len(rows)} offline_delta={deltas.mean():.4f} "
        f"oracle={oracle.mean():.4f} improved={np.mean(deltas > 0.001):.1%} "
        f"degraded={np.mean(deltas < -0.001):.1%} actions={dict(actions)}"
    )
    return {
        "n": len(rows),
        "offline_delta": float(deltas.mean()),
        "oracle_delta": float(oracle.mean()),
        "improved": float(np.mean(deltas > 0.001)),
        "degraded": float(np.mean(deltas < -0.001)),
        "actions": dict(actions),
    }


def offline_group_summaries(states: list[State], choices, name: str):
    rows = []
    for state, (idx, _scores) in zip(states, choices):
        cand = state.candidates[idx]
        rows.append((state.domain, state.r1_variant, cand.action, cand.delta_iou, max(c.delta_iou for c in state.candidates)))

    summaries = {}
    for group_name, key_idx in (("domain", 0), ("variant", 1)):
        group_summary = {}
        groups = sorted({row[key_idx] for row in rows})
        for group in groups:
            subset = [row for row in rows if row[key_idx] == group]
            deltas = np.asarray([row[3] for row in subset], dtype=np.float32)
            oracle = np.asarray([row[4] for row in subset], dtype=np.float32)
            actions = Counter(row[2] for row in subset)
            item = {
                "n": len(subset),
                "offline_delta": float(deltas.mean()),
                "oracle_delta": float(oracle.mean()),
                "improved": float(np.mean(deltas > 0.001)),
                "degraded": float(np.mean(deltas < -0.001)),
                "actions": dict(actions),
            }
            group_summary[group] = item
            print(
                f"{name}/{group_name}={group}: n={item['n']} offline_delta={item['offline_delta']:.4f} "
                f"oracle={item['oracle_delta']:.4f} improved={item['improved']:.1%} "
                f"degraded={item['degraded']:.1%} actions={item['actions']}"
            )
        summaries[group_name] = group_summary
    return summaries


def _choices_from_cached_scores(states: list[State], cached_scores: list[list[float]], gate):
    choices = []
    for state, scores in zip(states, cached_scores):
        if isinstance(gate, dict):
            idx = _choose_with_action_thresholds(state, scores, gate)
        else:
            idx = _choose_with_scalar_threshold(state, scores, float(gate))
        choices.append((idx, scores))
    return choices


def _cache_scores(model, states: list[State], grid: int, device: str) -> list[list[float]]:
    import torch

    torch_device = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    model.eval()
    return [score_candidates(model, state, grid, torch_device) for state in states]


def tune_scalar_threshold(model, val_states: list[State], grid: int, args):
    thresholds = np.linspace(args.threshold_min, args.threshold_max, args.threshold_steps)
    cached_scores = _cache_scores(model, val_states, grid, args.device)
    best = (None, -999.0)
    for th in thresholds:
        choices = _choices_from_cached_scores(val_states, cached_scores, float(th))
        deltas = [state.candidates[idx].delta_iou for state, (idx, _) in zip(val_states, choices)]
        mean_delta = float(np.mean(deltas))
        if mean_delta > best[1]:
            best = (float(th), mean_delta)
    print(f"best_scalar_threshold={best[0]:.4f} val_offline_delta={best[1]:.4f}")
    return best[0]


def tune_action_thresholds(model, val_states: list[State], grid: int, args):
    cached_scores = _cache_scores(model, val_states, grid, args.device)

    add_pos_values = np.linspace(args.add_pos_threshold_min, args.add_pos_threshold_max, args.action_threshold_steps)
    add_neg_values = np.linspace(args.add_neg_threshold_min, args.add_neg_threshold_max, args.action_threshold_steps)
    refine_values = np.linspace(args.refine_threshold_min, args.refine_threshold_max, args.action_threshold_steps)

    best_gate = None
    best_delta = -999.0
    best_objective = -999.0
    best_degraded = 1.0
    best_rates = {}
    for add_pos_th in add_pos_values:
        for add_neg_th in add_neg_values:
            for refine_th in refine_values:
                gate = {
                    "add_pos_point": float(add_pos_th),
                    "add_neg_point": float(add_neg_th),
                    "refine_box": float(refine_th),
                }
                choices = _choices_from_cached_scores(val_states, cached_scores, gate)
                deltas = np.asarray(
                    [state.candidates[idx].delta_iou for state, (idx, _) in zip(val_states, choices)],
                    dtype=np.float32,
                )
                actions = [state.candidates[idx].action for state, (idx, _) in zip(val_states, choices)]
                mean_delta = float(deltas.mean())
                degraded = float(np.mean(deltas < -0.001))
                add_neg_rate = float(np.mean([action == "add_neg_point" for action in actions]))
                refine_rate = float(np.mean([action == "refine_box" for action in actions]))
                if add_neg_rate > args.max_add_neg_rate:
                    continue
                if refine_rate > args.max_refine_rate:
                    continue
                if degraded > args.max_degraded_rate:
                    continue
                objective = (
                    mean_delta
                    - args.degraded_penalty * degraded
                    - args.add_neg_rate_penalty * add_neg_rate
                    - args.refine_rate_penalty * refine_rate
                )
                safer = (
                    degraded < best_degraded
                    or (
                        abs(degraded - best_degraded) <= 1e-8
                        and (add_neg_th + refine_th) > (best_gate or {}).get("add_neg_point", 0.0) + (best_gate or {}).get("refine_box", 0.0)
                    )
                )
                if objective > best_objective + 1e-8 or (abs(objective - best_objective) <= 1e-8 and safer):
                    best_objective = objective
                    best_delta = mean_delta
                    best_degraded = degraded
                    best_gate = gate
                    best_rates = {"add_neg_rate": add_neg_rate, "refine_rate": refine_rate}
    if best_gate is None:
        best_gate = {
            "add_pos_point": float(args.add_pos_threshold_max),
            "add_neg_point": float(args.add_neg_threshold_max),
            "refine_box": float(args.refine_threshold_max),
        }
        choices = _choices_from_cached_scores(val_states, cached_scores, best_gate)
        deltas = np.asarray(
            [state.candidates[idx].delta_iou for state, (idx, _) in zip(val_states, choices)],
            dtype=np.float32,
        )
        actions = [state.candidates[idx].action for state, (idx, _) in zip(val_states, choices)]
        best_delta = float(deltas.mean())
        best_degraded = float(np.mean(deltas < -0.001))
        best_objective = best_delta
        best_rates = {
            "add_neg_rate": float(np.mean([action == "add_neg_point" for action in actions])),
            "refine_rate": float(np.mean([action == "refine_box" for action in actions])),
        }
        print("No action gate satisfied the risk constraints; using the strictest searched gate.")
    print(
        f"best_action_gate={best_gate} val_offline_delta={best_delta:.4f} "
        f"objective={best_objective:.4f} degraded={best_degraded:.1%} rates={best_rates}"
    )
    return best_gate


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


def find_image_and_gt(state: State):
    from PIL import Image

    project_root = Path("/datanas01/nas01/Student-home/2025M_ZhangYang/SKILL")
    image_path = Path(state.image_path)
    gt_path = Path(state.gt_mask_path)
    if not image_path.is_absolute():
        image_path = project_root / image_path
    if not gt_path.is_absolute():
        gt_path = project_root / gt_path
    if image_path.exists() and gt_path.exists():
        image = np.asarray(Image.open(image_path).convert("RGB"))
        gt_raw = np.asarray(Image.open(gt_path))
        if state.domain == "voc":
            object_ids = [
                int(value) for value in np.unique(gt_raw) if int(value) not in (0, 255)
            ]
            if not object_ids:
                return None, None
            matching_ids = []
            class_path = gt_path.parent.parent / "SegmentationClass" / gt_path.name
            if state.target_class and class_path.exists():
                from qwen_voc_round1_grid_grounding import VOC_CLASS_IDS

                target_id = VOC_CLASS_IDS.get(state.target_class.strip().lower())
                if target_id is not None:
                    class_mask = np.asarray(Image.open(class_path), dtype=np.uint8)
                    for object_id in object_ids:
                        region = gt_raw == object_id
                        values = class_mask[region]
                        values = values[(values != 0) & (values != 255)]
                        class_id = int(np.bincount(values).argmax()) if values.size else None
                        if class_id == target_id:
                            matching_ids.append(object_id)
            candidates = matching_ids or object_ids
            best_id = max(
                candidates, key=lambda value: int(np.count_nonzero(gt_raw == value))
            )
            gt = gt_raw == best_id
        else:
            gt = gt_raw > 127
        return image, gt.astype(np.float32)

    if state.domain != "kvasir":
        return None, None
    img_dir = Path("/datanas01/nas01/Student-home/2025M_ZhangYang/SKILL/data/Kvasir-SEG/images")
    gt_dir = Path("/datanas01/nas01/Student-home/2025M_ZhangYang/SKILL/data/Kvasir-SEG/masks")
    for ext in (".jpg", ".png", ".jpeg"):
        img_path = img_dir / f"{state.img_id}{ext}"
        gt_path = gt_dir / f"{state.img_id}{ext}"
        if img_path.exists() and gt_path.exists():
            image = np.asarray(Image.open(img_path).convert("RGB"))
            gt = np.asarray(Image.open(gt_path).convert("L"))
            return image, (gt > 127).astype(np.float32)
    return None, None


def run_sam(predictor, image: np.ndarray, prompt, multimask_output: bool = False):
    sam_input = {}
    if prompt.box is not None:
        sam_input["box"] = np.asarray(prompt.box, dtype=np.float32)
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
    masks, scores, _ = predictor.predict(
        **sam_input, multimask_output=multimask_output
    )
    predictor.reset_image()
    index = int(np.argmax(scores)) if multimask_output else 0
    return masks[index].astype(np.float32)


def compute_iou(pred, gt) -> float:
    p = pred > 0.5
    g = gt > 0.5
    inter = int(np.count_nonzero(p & g))
    union = int(np.count_nonzero(p | g))
    return float(inter / max(union, 1))


def evaluate_sam(states: list[State], choices, args, name: str):
    from segment_anything import SamPredictor, sam_model_registry

    sam = sam_model_registry["vit_b"](checkpoint=str(args.sam_checkpoint))
    sam.to(args.sam_device)
    predictor = SamPredictor(sam)

    eval_states = states[: args.max_eval_states] if args.max_eval_states else states
    rows = []
    for idx, state in enumerate(eval_states):
        choice_idx, _scores = choices[idx]
        cand = state.candidates[choice_idx]
        image, gt = find_image_and_gt(state)
        if image is None:
            continue
        r1_iou = compute_iou(state.mask, gt)
        if cand.action == "keep":
            corrected_iou = r1_iou
        else:
            prompt = reconstruct_prompt(cand.prompt_params)
            mask = run_sam(
                predictor,
                image,
                prompt,
                multimask_output=getattr(args, "sam_multimask_output", False),
            )
            corrected_iou = r1_iou if mask is None else compute_iou(mask, gt)
        rows.append({
            "tid": state.tid,
            "action": cand.action,
            "source_action_type": cand.source_action_type,
            "r1_iou": r1_iou,
            "corrected_iou": corrected_iou,
            "delta_iou": corrected_iou - r1_iou,
            "recorded_delta": cand.delta_iou,
            "oracle_delta": max(c.delta_iou for c in state.candidates),
        })
        if (idx + 1) % 50 == 0:
            print_sam_summary(rows, f"{name} {idx+1}/{len(eval_states)}", compact=True)
    summary = print_sam_summary(rows, name, compact=False)
    return summary, rows


def print_sam_summary(rows, name: str, compact: bool):
    if not rows:
        print(f"{name}: no rows")
        return {}
    deltas = np.asarray([r["delta_iou"] for r in rows], dtype=np.float32)
    r1 = np.asarray([r["r1_iou"] for r in rows], dtype=np.float32)
    corr = np.asarray([r["corrected_iou"] for r in rows], dtype=np.float32)
    oracle = np.asarray([r["oracle_delta"] for r in rows], dtype=np.float32)
    actions = Counter(r["action"] for r in rows)
    summary = {
        "n": len(rows),
        "r1_iou": float(r1.mean()),
        "corrected_iou": float(corr.mean()),
        "delta_iou": float(deltas.mean()),
        "oracle_delta": float(oracle.mean()),
        "improved": float(np.mean(deltas > 0.001)),
        "degraded": float(np.mean(deltas < -0.001)),
        "actions": dict(actions),
    }
    print(
        f"{name}: n={len(rows)} r1={summary['r1_iou']:.4f} corr={summary['corrected_iou']:.4f} "
        f"delta={summary['delta_iou']:.4f} oracle={summary['oracle_delta']:.4f} "
        f"improved={summary['improved']:.1%} degraded={summary['degraded']:.1%} actions={dict(actions)}"
    )
    if not compact:
        for action in ROUND2_ACTIONS:
            subset = [r for r in rows if r["action"] == action]
            if subset:
                print_sam_summary(subset, f"  action={action}", compact=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("/datanas01/nas01/Student-home/2025M_ZhangYang/SKILL/data/mixed_two_round_full_2026-06-10"))
    parser.add_argument("--data-dirs", type=Path, nargs="+", default=None)
    parser.add_argument("--sam-checkpoint", type=Path, default=Path("/datanas01/nas01/Student-home/2025M_ZhangYang/SKILL/models/sam_vit_b_01ec64.pth"))
    parser.add_argument("--output-dir", type=Path, default=Path("/datanas01/nas01/Student-home/2025M_ZhangYang/SKILL/outputs/candidate_ranker"))
    parser.add_argument("--grid", type=int, default=14)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--huber-beta", type=float, default=0.05)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--sam-device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-load-states", type=int, default=None)
    parser.add_argument("--max-load-states-per-domain", type=int, default=None)
    parser.add_argument("--stratified-domain-split", action="store_true")
    parser.add_argument("--max-eval-states", type=int, default=200)
    parser.add_argument("--threshold-min", type=float, default=-0.05)
    parser.add_argument("--threshold-max", type=float, default=0.10)
    parser.add_argument("--threshold-steps", type=int, default=31)
    parser.add_argument("--gate-mode", choices=("action", "scalar"), default="action")
    parser.add_argument("--action-threshold-steps", type=int, default=11)
    parser.add_argument("--add-pos-threshold-min", type=float, default=-0.02)
    parser.add_argument("--add-pos-threshold-max", type=float, default=0.08)
    parser.add_argument("--add-neg-threshold-min", type=float, default=0.02)
    parser.add_argument("--add-neg-threshold-max", type=float, default=0.20)
    parser.add_argument("--refine-threshold-min", type=float, default=0.05)
    parser.add_argument("--refine-threshold-max", type=float, default=0.25)
    parser.add_argument("--degraded-penalty", type=float, default=0.0)
    parser.add_argument("--add-neg-rate-penalty", type=float, default=0.0)
    parser.add_argument("--refine-rate-penalty", type=float, default=0.0)
    parser.add_argument("--max-add-neg-rate", type=float, default=1.0)
    parser.add_argument("--max-refine-rate", type=float, default=1.0)
    parser.add_argument("--max-degraded-rate", type=float, default=1.0)
    parser.add_argument("--skip-sam-eval", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    data_dirs = args.data_dirs if args.data_dirs else [args.data_dir]
    if args.max_load_states_per_domain is not None:
        states = load_states_from_dirs_balanced(
            data_dirs, args.grid, args.max_load_states_per_domain
        )
    else:
        states = load_states_from_dirs(data_dirs, args.grid, args.max_load_states)
    if args.stratified_domain_split:
        train_states, val_states, test_states = split_by_domain_and_image(states, args.seed)
    else:
        train_states, val_states, test_states = split_by_image(states, args.seed)
    print(f"split train/val/test: {len(train_states)}/{len(val_states)}/{len(test_states)}")
    print(f"candidate actions: {dict(Counter(c.action for s in train_states for c in s.candidates))}")

    model = train_model(train_states, val_states, args.grid, args)
    import torch

    model_path = args.output_dir / "candidate_ranker.pt"
    torch.save(model.state_dict(), model_path)
    print(f"saved model: {model_path}")

    scalar_threshold = tune_scalar_threshold(model, val_states, args.grid, args)
    action_gate = tune_action_thresholds(model, val_states, args.grid, args)
    active_gate = action_gate if args.gate_mode == "action" else scalar_threshold

    choices = choose_candidates(model, test_states, args.grid, active_gate, args.device)
    scalar_choices = choose_candidates(model, test_states, args.grid, scalar_threshold, args.device)
    action_gate_choices = choose_candidates(model, test_states, args.grid, action_gate, args.device)
    oracle_choices = [(int(np.argmax([c.delta_iou for c in s.candidates])), []) for s in test_states]

    summaries = {
        "gate_mode": args.gate_mode,
        "scalar_threshold": scalar_threshold,
        "action_gate": action_gate,
        "risk_control": {
            "degraded_penalty": args.degraded_penalty,
            "add_neg_rate_penalty": args.add_neg_rate_penalty,
            "refine_rate_penalty": args.refine_rate_penalty,
            "max_add_neg_rate": args.max_add_neg_rate,
            "max_refine_rate": args.max_refine_rate,
            "max_degraded_rate": args.max_degraded_rate,
        },
        "offline_ranker": offline_summary(test_states, choices, "offline_ranker"),
        "offline_scalar_gate": offline_summary(test_states, scalar_choices, "offline_scalar_gate"),
        "offline_action_gate": offline_summary(test_states, action_gate_choices, "offline_action_gate"),
        "offline_oracle": offline_summary(test_states, oracle_choices, "offline_oracle"),
        "offline_ranker_groups": offline_group_summaries(test_states, choices, "offline_ranker"),
    }
    if not args.skip_sam_eval:
        sam_summary, sam_rows = evaluate_sam(test_states, choices, args, "sam_ranker")
        scalar_summary, scalar_rows = evaluate_sam(test_states, scalar_choices, args, "sam_scalar_gate")
        action_summary, action_rows = evaluate_sam(test_states, action_gate_choices, args, "sam_action_gate")
        oracle_summary, oracle_rows = evaluate_sam(test_states, oracle_choices, args, "sam_oracle_candidate")
        summaries["sam_ranker"] = sam_summary
        summaries["sam_scalar_gate"] = scalar_summary
        summaries["sam_action_gate"] = action_summary
        summaries["sam_oracle_candidate"] = oracle_summary
        (args.output_dir / "rows_ranker.json").write_text(json.dumps(sam_rows, indent=2), encoding="utf-8")
        (args.output_dir / "rows_scalar_gate.json").write_text(json.dumps(scalar_rows, indent=2), encoding="utf-8")
        (args.output_dir / "rows_action_gate.json").write_text(json.dumps(action_rows, indent=2), encoding="utf-8")
        (args.output_dir / "rows_oracle.json").write_text(json.dumps(oracle_rows, indent=2), encoding="utf-8")
    (args.output_dir / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(f"wrote {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
