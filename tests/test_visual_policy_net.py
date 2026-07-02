"""视觉策略网络冒烟测试：合成 focus_map，验证前向/训练/推理不报错。"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from instruction_focus_sam.visual_policy_net import (
    ROUND1_VISUAL_ACTIONS,
    ROUND2_VISUAL_ACTIONS,
    build_policy_net,
    count_parameters,
)
from instruction_focus_sam.visual_policy_dataset import PolicySample, to_tensor_batch


def _fake_focus(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((14, 14)).astype(np.float32)


def test_round1_forward_shape():
    model = build_policy_net("round1")
    x = torch.rand(4, 1, 14, 14)
    logits = model(x)
    assert logits.shape == (4, len(ROUND1_VISUAL_ACTIONS))


def test_round2_forward_two_channels():
    model = build_policy_net("round2")
    x = torch.rand(2, 2, 14, 14)
    logits = model(x)
    assert logits.shape == (2, len(ROUND2_VISUAL_ACTIONS))


def test_param_count_is_lightweight():
    # 轻量约束：round1 网络参数量应远小于 100K
    model = build_policy_net("round1")
    assert count_parameters(model) < 100_000


def test_predict_action_returns_valid_name():
    model = build_policy_net("round1")
    action = model.predict_action(torch.rand(1, 14, 14), ROUND1_VISUAL_ACTIONS)
    assert action in ROUND1_VISUAL_ACTIONS


def test_to_tensor_batch_round1():
    samples = [
        PolicySample("round1", "img0", "a polyp", _fake_focus(0), None, "point", "train"),
        PolicySample("round1", "img1", "a polyp", _fake_focus(1), None, "box", "train"),
    ]
    x, rows = to_tensor_batch(samples, grid_size=16)
    assert x.shape == (2, 1, 16, 16)
    assert len(rows) == 2


def test_training_step_reduces_loss():
    # 单个可分样本上过拟合，损失应下降
    model = build_policy_net("round1")
    x = torch.rand(8, 1, 14, 14)
    y = torch.randint(0, len(ROUND1_VISUAL_ACTIONS), (8,))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = torch.nn.CrossEntropyLoss()
    first = None
    for _ in range(50):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        if first is None:
            first = float(loss.item())
    assert float(loss.item()) < first
