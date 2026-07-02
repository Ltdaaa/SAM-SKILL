"""从轨迹数据集构建视觉策略网络的训练样本。

核心逻辑（round1，IoU 反推标签 / 从结果学策略）：
  对每个 (image_id, instruction) 组合，聚合其所有 round1 trial 的 (action, iou)，
  取平均 IoU 最高的 action 作为监督标签；视觉输入为该组合的 focus_map(14x14)。

切分复用 SFT jsonl 里的 split_group，保证与手工特征线性 baseline 严格可比。
round2 需要 round1 mask 通道（mask 缓存约 120GB，通常在训练机上才有），
故 mask 缺失时自动跳过该样本，Mac 端可仅验证 round1。
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class PolicySample:
    stage: str
    image_id: str
    instruction: str
    focus_map: np.ndarray  # (H, W) float32，round1 视觉输入
    mask: np.ndarray | None  # (H, W) float32，round2 状态通道；round1 为 None
    target_action: str
    split: str  # train / val / test


def _load_split_groups(sft_dir: Path) -> dict[str, str]:
    """读取 SFT 切分，返回 split_group -> split 映射，保证与 baseline 同切分。"""
    mapping: dict[str, str] = {}
    for split in ("train", "val", "test"):
        path = sft_dir / f"{split}.jsonl"
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                group = str(row.get("split_group", ""))
                if group:
                    mapping[group] = split
    return mapping


def _resolve_focus_path(traj_dir: Path, focus_rel: str) -> Path:
    return traj_dir / focus_rel


def build_round1_samples(
    traj_dir: Path,
    sft_dir: Path,
    *,
    limit: int | None = None,
) -> list[PolicySample]:
    """构建 round1 样本：IoU 反推最优工具作为标签。"""
    traj_dir = Path(traj_dir)
    split_map = _load_split_groups(Path(sft_dir))

    # 聚合每个 (image, instruction) 下各 action 的 IoU 列表与一份 focus_map 路径
    action_ious: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    focus_rel_of: dict[tuple[str, str], str] = {}
    group_of: dict[tuple[str, str], str] = {}

    traj_path = traj_dir / "trajectories.jsonl"
    with traj_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            image_id = str(row.get("image_id", ""))
            instruction = str(row.get("text_instruction", ""))
            key = (image_id, instruction)
            r1 = row.get("round1_step", {}) or {}
            action = r1.get("action_type")
            iou = r1.get("iou")
            if action is None or iou is None:
                continue
            action_ious[key][str(action)].append(float(iou))
            # 同组合 focus_map 内容一致，取任意一份路径即可
            focus_rel_of.setdefault(key, str(row.get("focus_artifact", {}).get("focus_map_path", "")))
            # 用 dataset_name::image_id 复原 split_group（与 SFT 对齐）
            group_of.setdefault(key, f"{row.get('dataset_name', '')}::{image_id}")

    samples: list[PolicySample] = []
    for key, per_action in action_ious.items():
        image_id, instruction = key
        # 取平均 IoU 最高的动作为标签
        best_action = max(per_action, key=lambda a: float(np.mean(per_action[a])))
        focus_rel = focus_rel_of.get(key, "")
        focus_path = _resolve_focus_path(traj_dir, focus_rel)
        if not focus_rel or not focus_path.exists():
            continue
        focus_map = np.load(focus_path).astype(np.float32)
        split = split_map.get(group_of.get(key, ""), "train")
        samples.append(
            PolicySample(
                stage="round1",
                image_id=image_id,
                instruction=instruction,
                focus_map=focus_map,
                mask=None,
                target_action=best_action,
                split=split,
            )
        )
        if limit is not None and len(samples) >= limit:
            break
    return samples


def to_tensor_batch(samples: Iterable[PolicySample], grid_size: int = 16):
    """把样本堆叠为 (X, y_actions) numpy 张量；round1 单通道。

    延迟 import torch，避免核心数据模块强依赖重库（沿用项目约定）。
    """
    import torch
    import torch.nn.functional as F

    rows = list(samples)
    if not rows:
        raise ValueError("no samples to batch")
    arrays = []
    for sample in rows:
        focus = torch.from_numpy(np.asarray(sample.focus_map, dtype=np.float32))[None, None]  # (1,1,H,W)
        focus = F.interpolate(focus, size=(grid_size, grid_size), mode="bilinear", align_corners=False)
        channels = [focus]
        if sample.mask is not None:
            mask = torch.from_numpy(np.asarray(sample.mask, dtype=np.float32))[None, None]
            mask = F.interpolate(mask, size=(grid_size, grid_size), mode="bilinear", align_corners=False)
            channels.append(mask)
        arrays.append(torch.cat(channels, dim=1))  # (1, C, H, W)
    x = torch.cat(arrays, dim=0)
    return x, rows


def split_samples(samples: Iterable[PolicySample]) -> dict[str, list[PolicySample]]:
    buckets: dict[str, list[PolicySample]] = {"train": [], "val": [], "test": []}
    for sample in samples:
        buckets.setdefault(sample.split, []).append(sample)
    return buckets
