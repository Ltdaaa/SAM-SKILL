"""训练轻量视觉策略网络（round1），并与手工特征线性 baseline 对比。

产出 AAAI 核心消融所需数据：
  - Baseline: 手工 8 标量特征 + 单层 softmax（visual_executor）
  - Ours    : focus_map 视觉张量 + 轻量 CNN（visual_policy_net）
两者使用同一 SFT 切分（train/val/test）与同一批 (image, instruction) 组合，严格可比。

Mac 端小样本冒烟（--limit 500 --epochs 5）验证逻辑；
Windows GPU 端跑全量（--epochs 50）出正式结果。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from instruction_focus_sam.visual_policy_dataset import (
    build_round1_samples,
    split_samples,
    to_tensor_batch,
)
from instruction_focus_sam.visual_policy_net import (
    action_names_for_stage,
    build_policy_net,
    count_parameters,
)
from instruction_focus_sam.visual_executor import (
    build_visual_executor_examples_from_sft,
    evaluate_visual_executor,
    train_visual_executor,
)


def _confusion(y_true: list[int], y_pred: list[int], num_actions: int) -> list[list[int]]:
    matrix = [[0] * num_actions for _ in range(num_actions)]
    for t, p in zip(y_true, y_pred):
        matrix[t][p] += 1
    return matrix


def train_cnn_round1(
    samples,
    *,
    grid_size: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    seed: int,
):
    import torch
    import torch.nn as nn

    torch.manual_seed(int(seed))
    action_names = action_names_for_stage("round1")
    action_index = {name: i for i, name in enumerate(action_names)}

    buckets = split_samples(samples)
    if not buckets["train"]:
        raise ValueError("训练集为空，检查数据切分")

    def prepare(split_samples_list):
        x, rows = to_tensor_batch(split_samples_list, grid_size=grid_size)
        y = torch.tensor([action_index[s.target_action] for s in rows], dtype=torch.long)
        return x, y

    x_train, y_train = prepare(buckets["train"])
    model = build_policy_net("round1")
    model.config = model.config.__class__(
        stage="round1",
        in_channels=model.config.in_channels,
        num_actions=model.config.num_actions,
        grid_size=grid_size,
        hidden=model.config.hidden,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for _ in range(max(int(epochs), 1)):
        optimizer.zero_grad()
        logits = model(x_train)
        loss = loss_fn(logits, y_train)
        loss.backward()
        optimizer.step()

    # 各切分评估
    result: dict[str, object] = {"num_params": count_parameters(model)}
    model.eval()
    with torch.no_grad():
        for split in ("train", "val", "test"):
            if not buckets[split]:
                result[split] = {"sample_count": 0, "accuracy": 0.0}
                continue
            x, y = prepare(buckets[split])
            pred = torch.argmax(model(x), dim=-1)
            correct = int((pred == y).sum().item())
            total = int(y.numel())
            result[split] = {
                "sample_count": total,
                "accuracy": float(correct / max(total, 1)),
                "confusion": _confusion(y.tolist(), pred.tolist(), len(action_names)),
            }
    result["action_names"] = list(action_names)
    return model, result


def train_baseline_round1(sft_dir: Path, epochs: int) -> dict[str, object]:
    """手工特征线性 baseline，直接复用现有 visual_executor。"""
    split_examples = {
        split: build_visual_executor_examples_from_sft(sft_dir / f"{split}.jsonl")
        for split in ("train", "val", "test")
    }
    policy = train_visual_executor(split_examples["train"], stage="round1", epochs=epochs)
    return {
        split: evaluate_visual_executor(policy, examples)
        for split, examples in split_examples.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traj-dir", type=Path, default=PROJECT_ROOT / "data" / "mixed_two_round_full_2026-06-10")
    parser.add_argument("--sft-dir", type=Path, default=PROJECT_ROOT / "data" / "qwen_two_round_sft_full_2026-06-12")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "visual_policy_net")
    parser.add_argument("--stage", type=str, default="round1", choices=["round1"])
    parser.add_argument("--grid-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None, help="限制样本数用于冒烟测试")
    parser.add_argument("--skip-baseline", action="store_true")
    args = parser.parse_args()

    import torch  # 触发依赖检查

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[1/3] 构建 round1 样本 (IoU 反推标签) ...")
    samples = build_round1_samples(args.traj_dir, args.sft_dir, limit=args.limit)
    print(f"      样本数: {len(samples)}")

    print(f"[2/3] 训练视觉 CNN 策略网络 ...")
    model, cnn_result = train_cnn_round1(
        samples,
        grid_size=args.grid_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
    )
    torch.save(model.state_dict(), args.out_dir / "round1_cnn.pt")

    summary: dict[str, object] = {
        "config": vars(args) | {"traj_dir": str(args.traj_dir), "sft_dir": str(args.sft_dir), "out_dir": str(args.out_dir)},
        "cnn": cnn_result,
    }

    if not args.skip_baseline:
        print(f"[3/3] 训练手工特征线性 baseline ...")
        summary["baseline_linear"] = train_baseline_round1(args.sft_dir, epochs=max(args.epochs, 100))

    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    # 精简对比输出
    cnn_test = cnn_result.get("test", {})
    print("\n===== 对比 (test) =====")
    print(f"CNN(视觉)      acc = {cnn_test.get('accuracy', 0):.4f}  params = {cnn_result.get('num_params')}")
    if not args.skip_baseline:
        base_test = summary["baseline_linear"]["test"]
        print(f"Linear(手工)   acc = {base_test.get('accuracy', 0):.4f}")
    print(f"\n完整结果: {args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
