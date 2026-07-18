"""轻量视觉策略网络：直接从 focus_map（及可选 round1 mask）学习 SAM 工具调度。

与 visual_executor.py 的手工特征线性分类器形成对照：
- baseline: 8 个手工标量 -> 单层 softmax
- 本模块 : 空间视觉张量 -> 小型 CNN -> 策略头

focus_map 为 DINOv3 patch grid（本数据集 14x14），故 backbone 刻意做小，
避免小数据过拟合；round2 额外拼接 round1 mask 通道作为状态输入。
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# 与 visual_executor 保持一致的动作空间，便于对齐评估
ROUND1_VISUAL_ACTIONS = ("point", "box", "point_box")
ROUND2_VISUAL_ACTIONS = (
    "keep", "add_pos_point", "add_neg_point", "add_pos_points",
    "add_neg_points", "add_pos_neg_points", "refine_box",
)


@dataclass(frozen=True)
class VisualPolicyConfig:
    stage: str  # "round1" 或 "round2"
    in_channels: int  # round1=1(focus), round2=2(focus+mask)
    num_actions: int
    grid_size: int = 16  # 输入统一插值到的方形边长
    hidden: int = 32  # 卷积通道基数


class VisualPolicyNet(nn.Module):
    """3 层卷积 + 全局平均池化 + 线性策略头，参数量 < 60K。"""

    def __init__(self, config: VisualPolicyConfig) -> None:
        super().__init__()
        self.config = config
        c = config.hidden
        # 空间特征提取：不下采样（14x14 本就很小），靠通道扩张增强表达
        self.features = nn.Sequential(
            nn.Conv2d(config.in_channels, c, kernel_size=3, padding=1),
            nn.GroupNorm(4, c),
            nn.GELU(),
            nn.Conv2d(c, c * 2, kernel_size=3, padding=1),
            nn.GroupNorm(4, c * 2),
            nn.GELU(),
            nn.Conv2d(c * 2, c * 2, kernel_size=3, padding=1),
            nn.GroupNorm(4, c * 2),
            nn.GELU(),
        )
        # 全局平均池化后接策略头，得到动作 logits
        self.head = nn.Linear(c * 2, config.num_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)，先统一插值到固定网格，兼容不同来源尺寸
        grid = self.config.grid_size
        if x.shape[-1] != grid or x.shape[-2] != grid:
            x = F.interpolate(x, size=(grid, grid), mode="bilinear", align_corners=False)
        feat = self.features(x)
        pooled = feat.mean(dim=(-1, -2))  # 全局平均池化 -> (B, C)
        return self.head(pooled)

    @torch.no_grad()
    def predict_action(self, x: torch.Tensor, action_names: tuple[str, ...]) -> str:
        """单样本推理：返回动作名。x 可为 (C,H,W) 或 (1,C,H,W)。"""
        self.eval()
        if x.dim() == 3:
            x = x.unsqueeze(0)
        logits = self.forward(x)
        index = int(torch.argmax(logits, dim=-1)[0].item())
        return action_names[index]


def build_policy_net(stage: str) -> VisualPolicyNet:
    """按阶段构建默认网络：round1 单通道，round2 双通道。"""
    if stage == "round1":
        cfg = VisualPolicyConfig(stage="round1", in_channels=1, num_actions=len(ROUND1_VISUAL_ACTIONS))
    elif stage == "round2":
        cfg = VisualPolicyConfig(stage="round2", in_channels=2, num_actions=len(ROUND2_VISUAL_ACTIONS))
    else:
        raise ValueError(f"unsupported stage: {stage}")
    return VisualPolicyNet(cfg)


def action_names_for_stage(stage: str) -> tuple[str, ...]:
    if stage == "round1":
        return ROUND1_VISUAL_ACTIONS
    if stage == "round2":
        return ROUND2_VISUAL_ACTIONS
    raise ValueError(f"unsupported stage: {stage}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
