from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark_fold_table import COCO_CLASSES, PASCAL_CLASSES, features, norm_class


def pascal_fold_map() -> dict[str, int]:
    return {name: i // 5 for i, name in enumerate(PASCAL_CLASSES)}


def coco_fold_map() -> dict[str, int]:
    return {name: i % 4 for i, name in enumerate(COCO_CLASSES)}


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def index_folds(rows: list[dict], fold_map: dict[str, int]) -> dict[int, list[int]]:
    folds = defaultdict(list)
    for idx, row in enumerate(rows):
        cls = norm_class(row.get("class_name", ""))
        if cls in fold_map:
            folds[fold_map[cls]].append(idx)
    return folds


def dice_from_iou(iou: float) -> float:
    return 0.0 if iou <= 0 else 2.0 * iou / (1.0 + iou)


def score_policy_iou(row: dict, policy: str) -> tuple[float, str]:
    if not row.get("valid"):
        return float(row.get("r1_iou", 0.0)), "invalid"
    if policy == "keep":
        return float(row["policies"]["keep"]["iou"]), "keep"
    if policy == "sam_score":
        got = row["policies"].get("sam_score")
        if got:
            return float(got["iou"]), str(got["candidate"])
        cand = max(row["candidates"], key=lambda c: float(c.get("sam_score", 0.0)))
        return float(cand["iou"]), str(cand["name"])
    raise ValueError(policy)


def build_value_training(rows: list[dict], indices: list[int]) -> tuple[np.ndarray, np.ndarray]:
    x, y = [], []
    for idx in indices:
        row = rows[idx]
        if not row.get("valid"):
            continue
        keep_iou = float(row["policies"]["keep"]["iou"])
        for cand in row["candidates"]:
            x.append(features(row, cand))
            y.append(float(cand["iou"]) - keep_iou)
    return np.asarray(x, np.float32), np.asarray(y, np.float32)


def predict_scores(row: dict, model) -> list[float]:
    x = np.asarray([features(row, cand) for cand in row["candidates"]], np.float32)
    return model.predict(x).astype(float).tolist()


def choose_value(row: dict, scores: list[float], gate: float, keep_bias: float) -> tuple[float, str]:
    keep_idx = next(i for i, cand in enumerate(row["candidates"]) if cand["name"] == "keep")
    adjusted = list(scores)
    adjusted[keep_idx] += keep_bias
    best = int(np.argmax(adjusted))
    chosen = best if adjusted[best] > adjusted[keep_idx] + gate else keep_idx
    cand = row["candidates"][chosen]
    return float(cand["iou"]), str(cand["name"])


def eval_policy(rows: list[dict], indices: list[int], policy: str) -> dict:
    ious, dscs, actions = [], [], []
    for idx in indices:
        iou, action = score_policy_iou(rows[idx], policy)
        ious.append(iou)
        dscs.append(dice_from_iou(iou))
        actions.append(action)
    return {
        "miou": float(np.mean(ious)) if ious else 0.0,
        "dsc": float(np.mean(dscs)) if dscs else 0.0,
        "actions": dict(Counter(actions)),
    }


def eval_value(rows: list[dict], indices: list[int], pred: dict[int, list[float]], gate: float, keep_bias: float) -> dict:
    ious, dscs, actions = [], [], []
    for idx in indices:
        row = rows[idx]
        if not row.get("valid"):
            iou, action = float(row.get("r1_iou", 0.0)), "invalid"
        else:
            iou, action = choose_value(row, pred[idx], gate=gate, keep_bias=keep_bias)
        ious.append(iou)
        dscs.append(dice_from_iou(iou))
        actions.append(action)
    return {
        "miou": float(np.mean(ious)) if ious else 0.0,
        "dsc": float(np.mean(dscs)) if dscs else 0.0,
        "actions": dict(Counter(actions)),
    }


def best_gate(rows: list[dict], indices: list[int], pred: dict[int, list[float]]) -> tuple[float, float]:
    best_key, best = None, (0.0, 0.0)
    for gate in [-0.02, 0.0, 0.01, 0.02, 0.05]:
        for keep_bias in [-0.05, -0.02, 0.0, 0.02, 0.05]:
            got = eval_value(rows, indices, pred, gate=gate, keep_bias=keep_bias)
            key = (got["miou"], got["dsc"])
            if best_key is None or key > best_key:
                best_key, best = key, (gate, keep_bias)
    return best


def summarize_variant(name: str, benchmark: str, dataset: str, rows: list[dict], folds: dict[int, list[int]], mode: str) -> dict:
    fold_metrics = {}
    for fold in range(4):
        test = folds.get(fold, [])
        train = [idx for f, vals in folds.items() if f != fold for idx in vals if rows[idx].get("valid")]
        if mode in {"keep", "sam_score"}:
            fold_metrics[fold] = eval_policy(rows, test, mode)
        elif mode in {"value_no_gate", "value_gate"}:
            x_train, y_train = build_value_training(rows, train)
            model = make_pipeline(
                StandardScaler(),
                HistGradientBoostingRegressor(max_iter=180, learning_rate=0.05, max_leaf_nodes=31, random_state=42),
            )
            model.fit(x_train, y_train)
            train_pred = {idx: predict_scores(rows[idx], model) for idx in train}
            test_pred = {idx: predict_scores(rows[idx], model) for idx in test if rows[idx].get("valid")}
            if mode == "value_gate":
                gate, keep_bias = best_gate(rows, train, train_pred)
            else:
                gate, keep_bias = -1e9, 0.0
            fold_metrics[fold] = eval_value(rows, test, test_pred, gate=gate, keep_bias=keep_bias)
            fold_metrics[fold]["gate"] = gate
            fold_metrics[fold]["keep_bias"] = keep_bias
        else:
            raise ValueError(mode)

    all_indices = [idx for fold in range(4) for idx in folds.get(fold, [])]
    valid = sum(1 for idx in all_indices if rows[idx].get("valid"))
    return {
        "Benchmark": benchmark,
        "Dataset": dataset,
        "Method": name,
        "Fold-0 mIoU": fold_metrics[0]["miou"] * 100,
        "Fold-0 DSC": fold_metrics[0]["dsc"] * 100,
        "Fold-1 mIoU": fold_metrics[1]["miou"] * 100,
        "Fold-1 DSC": fold_metrics[1]["dsc"] * 100,
        "Fold-2 mIoU": fold_metrics[2]["miou"] * 100,
        "Fold-2 DSC": fold_metrics[2]["dsc"] * 100,
        "Fold-3 mIoU": fold_metrics[3]["miou"] * 100,
        "Fold-3 DSC": fold_metrics[3]["dsc"] * 100,
        "Mean mIoU": float(np.mean([fold_metrics[f]["miou"] for f in range(4)])) * 100,
        "Mean DSC": float(np.mean([fold_metrics[f]["dsc"] for f in range(4)])) * 100,
        "Samples": len(all_indices),
        "Valid": valid,
        "fold_details": fold_metrics,
    }


def run_dataset(benchmark: str, dataset: str, fold_map: dict[str, int], base_rows_path: Path, rcp_rows_path: Path) -> list[dict]:
    base_rows = load_rows(base_rows_path)
    rcp_rows = load_rows(rcp_rows_path)
    base_folds = index_folds(base_rows, fold_map)
    rcp_folds = index_folds(rcp_rows, fold_map)
    return [
        summarize_variant("Baseline SAM Prompting", benchmark, dataset, base_rows, base_folds, "keep"),
        summarize_variant("+ Recall-enhanced Proposal", benchmark, dataset, rcp_rows, rcp_folds, "keep"),
        summarize_variant("+ Candidate Correction", benchmark, dataset, rcp_rows, rcp_folds, "sam_score"),
        summarize_variant("+ Value Routing", benchmark, dataset, rcp_rows, rcp_folds, "value_no_gate"),
        summarize_variant("Full SkillSAM", benchmark, dataset, rcp_rows, rcp_folds, "value_gate"),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--voc-base-rows", type=Path, required=True)
    parser.add_argument("--voc-rcp-rows", type=Path, required=True)
    parser.add_argument("--coco-base-rows", type=Path, required=True)
    parser.add_argument("--coco-rcp-rows", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    results += run_dataset("PASCAL-5i", "VOC2012", pascal_fold_map(), args.voc_base_rows, args.voc_rcp_rows)
    results += run_dataset("COCO-20i", "coco9k_80", coco_fold_map(), args.coco_base_rows, args.coco_rcp_rows)

    with (args.out_dir / "ablation_summary.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    fieldnames = [
        "Benchmark", "Dataset", "Method",
        "Fold-0 mIoU", "Fold-0 DSC", "Fold-1 mIoU", "Fold-1 DSC",
        "Fold-2 mIoU", "Fold-2 DSC", "Fold-3 mIoU", "Fold-3 DSC",
        "Mean mIoU", "Mean DSC", "Samples", "Valid",
    ]
    with (args.out_dir / "ablation_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({k: row[k] for k in fieldnames})

    for row in results:
        print(
            f"{row['Benchmark']} {row['Method']}: "
            f"mIoU={row['Mean mIoU']:.4f}, DSC={row['Mean DSC']:.4f}, "
            f"samples={row['Samples']}, valid={row['Valid']}"
        )


if __name__ == "__main__":
    main()
