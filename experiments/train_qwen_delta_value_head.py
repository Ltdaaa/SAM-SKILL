"""Train a listwise Delta-IoU head on frozen Qwen-VL candidate representations."""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np

from train_qwen_candidate_verifier_lora import messages


def candidate_map(row: dict) -> dict[str, dict]:
    return {candidate["name"]: candidate for candidate in row["candidates"]}


def parameter_features(params: dict, image_width: float = 500.0, image_height: float = 500.0) -> list[float]:
    box = params.get("box") if isinstance(params.get("box"), list) and len(params["box"]) == 4 else None
    positives = list(params.get("points") or [])
    if params.get("point") is not None:
        positives.append(params["point"])
    negatives = list(params.get("negative_points") or [])

    def point_stats(points: list[list[float]]) -> list[float]:
        if not points:
            return [0.0, 0.0, 0.0]
        values = np.asarray(points, dtype=np.float32)
        return [float(len(points) / 5.0), float(values[:, 0].mean() / image_width), float(values[:, 1].mean() / image_height)]

    if box is None:
        box_features = [0.0] * 6
    else:
        x1, y1, x2, y2 = [float(value) for value in box]
        width, height = max(x2 - x1, 0.0), max(y2 - y1, 0.0)
        box_features = [
            1.0,
            ((x1 + x2) / 2) / image_width,
            ((y1 + y2) / 2) / image_height,
            width / image_width,
            height / image_height,
            width * height / (image_width * image_height),
        ]
    return box_features + point_stats(positives) + point_stats(negatives)


def region_mean(values: np.ndarray, region: np.ndarray) -> float:
    return float(values[region].mean()) if np.any(region) else 0.0


def boundary_rate(mask: np.ndarray) -> float:
    horizontal = np.count_nonzero(mask[:, 1:] != mask[:, :-1])
    vertical = np.count_nonzero(mask[1:, :] != mask[:-1, :])
    return float((horizontal + vertical) / max(mask.size, 1))


def spatial_features(tensor: np.ndarray) -> list[float]:
    values = tensor.astype(np.float32) / 255.0
    rgb = values[:3]
    focus = values[3]
    r1 = values[4] > 0.5
    r2 = values[5] > 0.5
    added = values[6] > 0.5
    removed = values[7] > 0.5
    union = r1 | r2
    output = [
        float(r1.mean()),
        float(r2.mean()),
        float(added.mean()),
        float(removed.mean()),
        float((r1 & r2).sum() / max(union.sum(), 1)),
        boundary_rate(r1),
        boundary_rate(r2),
        region_mean(focus, r1),
        region_mean(focus, r2),
        region_mean(focus, added),
        region_mean(focus, removed),
        region_mean(focus, ~r2),
    ]
    for region in (r2, added, removed):
        for channel in rgb:
            output.append(region_mean(channel, region))
    return output


def build_scalar_features(rows: list[dict], records: list[dict], spatial: np.ndarray) -> np.ndarray:
    output = []
    for record in records:
        row = rows[record["row"]]
        cmap = candidate_map(row)
        candidate = cmap[record["candidate"]]
        candidate_index = next(index for index, item in enumerate(row["candidates"]) if item["name"] == record["candidate"])
        keep_score = float(cmap["keep"]["sam_score"])
        output.append(
            [
                float(candidate["sam_score"]),
                float(candidate["sam_score"] - keep_score),
                float(record["change_ratio"]),
            ]
            + parameter_features(candidate["params"])
            + spatial_features(spatial[record["row"], candidate_index])
        )
    return np.asarray(output, dtype=np.float32)


def extract_qwen_features(args, records: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    cache = args.output_dir / "qwen_features.npz"
    if cache.exists():
        payload = np.load(cache)
        if len(payload["hidden"]) == len(records):
            return payload["hidden"], payload["p_update"]

    import torch
    from peft import PeftModel
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(
        args.model_path, trust_remote_code=True, min_pixels=224 * 224, max_pixels=896 * 896
    )
    processor.tokenizer.padding_side = "right"
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path,
        device_map=args.device,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, str(args.lora_path), is_trainable=False)
    model.eval()
    token_a = processor.tokenizer.encode("A", add_special_tokens=False)
    token_b = processor.tokenizer.encode("B", add_special_tokens=False)
    if len(token_a) != 1 or len(token_b) != 1:
        raise RuntimeError(f"Expected one-token labels, got A={token_a}, B={token_b}")

    hidden_rows, probabilities = [], []
    for start in range(0, len(records), args.extract_batch_size):
        batch = records[start : start + args.extract_batch_size]
        images, prompts = [], []
        for record in batch:
            image = Image.open(record["path"]).convert("RGB")
            prompt_messages = messages(image, record["instruction"], record["skill"])
            prompts.append(processor.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True))
            images.append(image)
        inputs = processor(text=prompts, images=images, padding=True, return_tensors="pt")
        inputs = {key: value.to(args.device) if hasattr(value, "to") else value for key, value in inputs.items()}
        with torch.inference_mode():
            outputs = model(**inputs, output_hidden_states=True, return_dict=True, use_cache=False)
        hidden = outputs.hidden_states[-1]
        last_index = inputs["attention_mask"].long().sum(dim=1) - 1
        row_index = torch.arange(hidden.shape[0], device=hidden.device)
        pooled = hidden[row_index, last_index]
        logits = outputs.logits[row_index, last_index][:, [token_a[0], token_b[0]]].float()
        hidden_rows.append(pooled.to(torch.float16).cpu().numpy())
        probabilities.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        if min(start + args.extract_batch_size, len(records)) % 100 == 0:
            print(f"features {min(start + args.extract_batch_size, len(records))}/{len(records)}", flush=True)
        del outputs, hidden, pooled, logits, inputs
    hidden_array = np.concatenate(hidden_rows)
    probability_array = np.concatenate(probabilities).astype(np.float32)
    np.savez(cache, hidden=hidden_array, p_update=probability_array)
    del model, base
    torch.cuda.empty_cache()
    return hidden_array, probability_array


def make_grouped(
    rows: list[dict],
    records: list[dict],
    hidden: np.ndarray,
    scalar: np.ndarray,
    p_update: np.ndarray,
    shortlist: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    names = shortlist[1:]
    name_index = {name: index for index, name in enumerate(names)}
    row_count, candidate_count = len(rows), len(names)
    hidden_grouped = np.zeros((row_count, candidate_count, hidden.shape[1]), dtype=np.float16)
    scalar_grouped = np.zeros((row_count, candidate_count, scalar.shape[1] + 1), dtype=np.float32)
    deltas = np.zeros((row_count, candidate_count), dtype=np.float32)
    name_ids = np.zeros((row_count, candidate_count), dtype=np.int64)
    seen = np.zeros((row_count, candidate_count), dtype=np.bool_)
    for index, record in enumerate(records):
        column = name_index[record["candidate"]]
        row = record["row"]
        hidden_grouped[row, column] = hidden[index]
        scalar_grouped[row, column] = np.concatenate([scalar[index], [p_update[index]]])
        deltas[row, column] = record["delta"]
        name_ids[row, column] = column
        seen[row, column] = True
    if not seen.all():
        raise RuntimeError(f"Missing {int((~seen).sum())} row/candidate records")
    return hidden_grouped, scalar_grouped, deltas, name_ids


def standardize_scalars(values: np.ndarray, train_indices: list[int]) -> tuple[np.ndarray, dict]:
    train = values[train_indices].reshape(-1, values.shape[-1])
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std[std < 1e-5] = 1.0
    return (values - mean) / std, {"mean": mean.tolist(), "std": std.tolist()}


def build_head(hidden_size: int, scalar_size: int, candidate_count: int):
    import torch
    import torch.nn as nn

    class DeltaHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden = nn.Sequential(
                nn.LayerNorm(hidden_size), nn.Linear(hidden_size, 192), nn.GELU(), nn.Dropout(0.25)
            )
            self.scalar = nn.Sequential(nn.Linear(scalar_size, 64), nn.GELU(), nn.Dropout(0.10))
            self.embedding = nn.Embedding(candidate_count, 24)
            self.trunk = nn.Sequential(
                nn.Linear(192 + 64 + 24, 160), nn.GELU(), nn.Dropout(0.20),
                nn.Linear(160, 96), nn.GELU(),
            )
            self.gain = nn.Linear(96, 1)
            self.risk = nn.Linear(96, 1)

        def forward(self, hidden, scalar, names):
            merged = torch.cat([self.hidden(hidden.float()), self.scalar(scalar), self.embedding(names)], dim=-1)
            state = self.trunk(merged)
            return self.gain(state).squeeze(-1), self.risk(state).squeeze(-1)

    return DeltaHead()


def objective(gain, risk, target):
    import torch
    import torch.nn.functional as functional

    weight = 1.0 + 3.0 * (target >= 0.01).float() + 2.0 * torch.clamp(target.abs() / 0.05, max=4.0)
    value = (functional.smooth_l1_loss(gain, target, beta=0.02, reduction="none") * weight).mean()
    unsafe = (target < 0).float()
    risk_loss = functional.binary_cross_entropy_with_logits(risk, unsafe)
    zero = torch.zeros((gain.shape[0], 1), device=gain.device)
    predicted = torch.cat([zero, gain], dim=1)
    truth = torch.cat([zero, target], dim=1)
    oracle = truth.argmax(dim=1)
    oracle = torch.where(truth.max(dim=1).values >= 0.01, oracle, torch.zeros_like(oracle))
    oracle_ce = functional.cross_entropy(predicted / 0.04, oracle)
    soft_target = torch.softmax(truth / 0.03, dim=1)
    listwise = -(soft_target * torch.log_softmax(predicted / 0.04, dim=1)).sum(dim=1).mean()
    best = truth.argmax(dim=1)
    best_pred = predicted.gather(1, best[:, None])
    true_gap = truth.gather(1, best[:, None]) - truth
    pair_mask = true_gap >= 0.01
    pairwise = functional.softplus(-(best_pred - predicted) / 0.04)[pair_mask].mean() if pair_mask.any() else gain.sum() * 0
    loss = value + 0.18 * risk_loss + 0.45 * oracle_ce + 0.30 * listwise + 0.20 * pairwise
    return loss, {
        "value": float(value.detach()),
        "risk": float(risk_loss.detach()),
        "oracle_ce": float(oracle_ce.detach()),
        "listwise": float(listwise.detach()),
        "pairwise": float(pairwise.detach()),
    }


def predict(head, hidden, scalar, names, indices, device, batch_size=32):
    import torch

    head.eval()
    gains, risks = [], []
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            batch = indices[start : start + batch_size]
            gain, risk = head(
                torch.from_numpy(hidden[batch]).to(device),
                torch.from_numpy(scalar[batch]).to(device),
                torch.from_numpy(names[batch]).to(device),
            )
            gains.append(gain.cpu().numpy())
            risks.append(torch.sigmoid(risk).cpu().numpy())
    return np.concatenate(gains), np.concatenate(risks)


def policy_metrics(rows, indices, deltas, gains, risks, policy):
    utility = gains - policy["risk_weight"] * risks
    utility = np.where(risks <= policy["risk_gate"], utility, -1e9)
    choices = utility.argmax(axis=1)
    best = utility[np.arange(len(indices)), choices]
    selected = np.where(best >= policy["gain_gate"], deltas[indices, choices], 0.0)
    r1 = np.asarray([rows[index]["r1_iou"] for index in indices])
    return {
        "n": len(indices),
        "r1_iou": float(r1.mean()),
        "r2_iou": float((r1 + selected).mean()),
        "delta_iou": float(selected.mean()),
        "improved_rate": float(np.mean(selected > 0)),
        "degraded_rate": float(np.mean(selected < 0)),
        "action_rate": float(np.mean(selected != 0)),
    }


def tune_policy(rows, indices, deltas, gains, risks, max_degraded):
    best = None
    for risk_weight in (0.0, 0.01, 0.03, 0.06, 0.10):
        for risk_gate in (0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
            for gain_gate in list(np.linspace(-0.01, 0.12, 66)) + [1e9]:
                policy = {"risk_weight": risk_weight, "risk_gate": risk_gate, "gain_gate": float(gain_gate)}
                metrics = policy_metrics(rows, indices, deltas, gains, risks, policy)
                if metrics["degraded_rate"] > max_degraded:
                    continue
                key = (metrics["delta_iou"], -metrics["degraded_rate"], metrics["action_rate"])
                if best is None or key > best[0]:
                    best = (key, policy, metrics)
    return best[1], best[2]


def topk_metrics(deltas: np.ndarray, gains: np.ndarray, risks: np.ndarray, indices: list[int], risk_weight: float, count: int):
    utility = gains - risk_weight * risks
    ranked = np.argsort(-utility, axis=1)[:, :count]
    chosen = np.maximum(0.0, np.take_along_axis(deltas[indices], ranked, axis=1).max(axis=1))
    full = np.maximum(0.0, deltas[indices].max(axis=1))
    return {
        "delta_iou": float(chosen.mean()),
        "captured_oracle_gain": float(chosen.sum() / max(full.sum(), 1e-9)),
        "positive_recall": float(np.mean(chosen > 0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--spatial", type=Path, required=True)
    parser.add_argument("--lora-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-samples", type=int, default=600)
    parser.add_argument("--extract-batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-degraded", type=float, default=0.10)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    rows = [json.loads(line) for line in args.rows.read_text().splitlines()][: args.max_samples]
    payload = json.loads(args.records.read_text())
    shortlist, records = payload["shortlist"], payload["records"]
    records = [record for record in records if record["row"] < len(rows)]
    spatial = np.load(args.spatial)["spatial"][: len(rows)]
    hidden, p_update = extract_qwen_features(args, records)
    scalar = build_scalar_features(rows, records, spatial)
    hidden, scalar, deltas, names = make_grouped(rows, records, hidden, scalar, p_update, shortlist)

    indices = list(range(len(rows)))
    random.Random(args.seed).shuffle(indices)
    train_end, val_end = int(0.8 * len(indices)), int(0.9 * len(indices))
    train_indices, val_indices, test_indices = indices[:train_end], indices[train_end:val_end], indices[val_end:]
    scalar, normalization = standardize_scalars(scalar, train_indices)

    import torch

    torch.manual_seed(args.seed)
    head = build_head(hidden.shape[-1], scalar.shape[-1], len(shortlist) - 1).to(args.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=4e-4, weight_decay=2e-3)
    best = None
    stale = 0
    rng = random.Random(args.seed)
    for epoch in range(1, args.epochs + 1):
        head.train()
        order = train_indices.copy()
        rng.shuffle(order)
        epoch_losses = []
        for start in range(0, len(order), 16):
            batch = order[start : start + 16]
            gain, risk = head(
                torch.from_numpy(hidden[batch]).to(args.device),
                torch.from_numpy(scalar[batch]).to(args.device),
                torch.from_numpy(names[batch]).to(args.device),
            )
            loss, _ = objective(gain, risk, torch.from_numpy(deltas[batch]).to(args.device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
        val_gain, val_risk = predict(head, hidden, scalar, names, val_indices, args.device)
        policy, val_metrics = tune_policy(rows, val_indices, deltas, val_gain, val_risk, args.max_degraded)
        key = (val_metrics["delta_iou"], -val_metrics["degraded_rate"])
        if best is None or key > best[0]:
            best = (key, copy.deepcopy(head.state_dict()), policy, val_metrics, epoch)
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(
                f"epoch={epoch} loss={np.mean(epoch_losses):.4f} val_delta={val_metrics['delta_iou']:.4f} "
                f"degraded={val_metrics['degraded_rate']:.3f} best={best[0][0]:.4f}",
                flush=True,
            )
        if stale >= args.patience:
            break

    head.load_state_dict(best[1])
    policy = best[2]
    val_gain, val_risk = predict(head, hidden, scalar, names, val_indices, args.device)
    test_gain, test_risk = predict(head, hidden, scalar, names, test_indices, args.device)
    val_metrics = policy_metrics(rows, val_indices, deltas, val_gain, val_risk, policy)
    test_metrics = policy_metrics(rows, test_indices, deltas, test_gain, test_risk, policy)
    risk_weight = policy["risk_weight"]
    summary = {
        "split": {"train": len(train_indices), "val": len(val_indices), "test": len(test_indices)},
        "shortlist": shortlist,
        "best_epoch": best[4],
        "policy": policy,
        "val": val_metrics,
        "test": test_metrics,
        "topk": {
            "val": {str(k): topk_metrics(deltas, val_gain, val_risk, val_indices, risk_weight, k) for k in (1, 2, 3, 5)},
            "test": {str(k): topk_metrics(deltas, test_gain, test_risk, test_indices, risk_weight, k) for k in (1, 2, 3, 5)},
        },
    }
    torch.save({"head": head.state_dict(), "normalization": normalization, "shortlist": shortlist}, args.output_dir / "value_head.pt")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
