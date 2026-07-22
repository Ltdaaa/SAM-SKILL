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


PASCAL_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "dining table", "dog", "horse", "motorbike", "person",
    "potted plant", "sheep", "sofa", "train", "tv monitor",
]

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]


def pascal_fold_map() -> dict[str, int]:
    return {name: i // 5 for i, name in enumerate(PASCAL_CLASSES)}


def coco_fold_map() -> dict[str, int]:
    # Standard COCO-20i class split: class indices are assigned by index modulo 4.
    return {name: i % 4 for i, name in enumerate(COCO_CLASSES)}


def norm_class(name: str) -> str:
    normalized = name.replace("_", " ").strip().lower()
    aliases = {
        "aeroplane": "aeroplane",
        "airplane": "airplane",
        "diningtable": "dining table",
        "dining table": "dining table",
        "pottedplant": "potted plant",
        "potted plant": "potted plant",
        "tvmonitor": "tv monitor",
        "tv monitor": "tv monitor",
        "motorbike": "motorbike",
        "motorcycle": "motorcycle",
    }
    return aliases.get(normalized, normalized)


def action_id(name: str) -> int:
    if name == "keep":
        return 0
    if name == "refine_box_mask":
        return 1
    if name.startswith("switch_box_") and name.endswith("_center"):
        return 2
    if name.startswith("switch_box_"):
        return 3
    return 4


def features(row: dict, cand: dict) -> list[float]:
    keep = next(c for c in row["candidates"] if c["name"] == "keep")
    name = cand["name"]
    src = float(cand.get("source_index", 0))
    sam = float(cand.get("sam_score", 0))
    det = float(cand.get("detector_score", 0))
    ksam = float(keep.get("sam_score", 0))
    kdet = float(keep.get("detector_score", 0))
    box_count = max(float(row.get("box_count", 0)), 1.0)
    cand_count = max(float(row.get("candidate_count", 0)), 1.0)
    r1 = float(row.get("r1_iou", 0))
    aid = action_id(name)
    onehot = [float(aid == i) for i in range(5)]
    return [
        *onehot,
        src, src / box_count, box_count, cand_count,
        sam, det, ksam, kdet, sam - ksam, det - kdet,
        sam * det, r1,
        float(src == 0), float(src == 1), float(src >= 2),
        float(sam > ksam), float(det > kdet),
    ]


def load_rows(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def build(rows: list[dict], indices: list[int]):
    x, y = [], []
    for ri in indices:
        row = rows[ri]
        if not row.get("valid"):
            continue
        keep_iou = float(row["policies"]["keep"]["iou"])
        for cand in row["candidates"]:
            x.append(features(row, cand))
            y.append(float(cand["iou"]) - keep_iou)
    return np.asarray(x, np.float32), np.asarray(y, np.float32)


def predict_scores(row: dict, model) -> list[float]:
    x = np.asarray([features(row, c) for c in row["candidates"]], np.float32)
    return model.predict(x).astype(float).tolist()


def select_iou(row: dict, scores: list[float], gate: float, keep_bias: float) -> tuple[float, str]:
    keep_idx = next(i for i, c in enumerate(row["candidates"]) if c["name"] == "keep")
    scores = list(scores)
    scores[keep_idx] += keep_bias
    best = int(np.argmax(scores))
    chosen = best if scores[best] > scores[keep_idx] + gate else keep_idx
    cand = row["candidates"][chosen]
    return float(cand["iou"]), cand["name"]


def eval_indices(
    rows: list[dict],
    indices: list[int],
    pred_by_ri: dict[int, list[float]],
    gate: float,
    keep_bias: float,
    valid_only: bool = False,
):
    ious, dscs, actions = [], [], []
    for ri in indices:
        row = rows[ri]
        if valid_only and not row.get("valid"):
            continue
        if not row.get("valid"):
            iou = float(row.get("r1_iou", 0.0))
            action = "invalid"
        else:
            iou, action = select_iou(row, pred_by_ri[ri], gate, keep_bias)
        ious.append(iou)
        dscs.append(0.0 if iou <= 0 else (2.0 * iou / (1.0 + iou)))
        actions.append(action)
    return {
        "n": len(indices),
        "miou": float(np.mean(ious)) if ious else 0.0,
        "dsc": float(np.mean(dscs)) if dscs else 0.0,
        "actions": dict(Counter(actions)),
    }


def find_best_gate(rows: list[dict], indices: list[int], pred_by_ri: dict[int, list[float]]):
    gates = [-1e9, -0.02, 0.0, 0.01, 0.02, 0.05]
    best = None
    for gate in gates:
        for keep_bias in [-0.05, -0.02, 0.0, 0.02, 0.05]:
            got = eval_indices(rows, indices, pred_by_ri, gate, keep_bias)
            key = (got["miou"], got["dsc"])
            if best is None or key > best[0]:
                best = (key, gate, keep_bias)
    return float(best[1]), float(best[2])


def summarize_benchmark(
    rows: list[dict],
    fold_map: dict[str, int],
    benchmark: str,
    dataset: str,
    method: str,
    valid_only: bool = False,
):
    folds = defaultdict(list)
    unknown = Counter()
    for i, row in enumerate(rows):
        cls = norm_class(row.get("class_name", ""))
        if cls in fold_map:
            folds[fold_map[cls]].append(i)
        else:
            unknown[cls] += 1

    pred_all: dict[int, list[float]] = {}
    fold_metrics = {}
    for fold in range(4):
        test = folds.get(fold, [])
        train = [idx for f, vals in folds.items() if f != fold for idx in vals if rows[idx].get("valid")]
        x, y = build(rows, train)
        model = make_pipeline(
            StandardScaler(),
            HistGradientBoostingRegressor(max_iter=180, learning_rate=0.05, max_leaf_nodes=31, random_state=42),
        )
        model.fit(x, y)
        train_pred = {ri: predict_scores(rows[ri], model) for ri in train}
        gate, keep_bias = find_best_gate(rows, train, train_pred)
        test_pred = {ri: predict_scores(rows[ri], model) for ri in test if rows[ri].get("valid")}
        for ri in test:
            if rows[ri].get("valid"):
                pred_all[ri] = test_pred[ri]
        fold_metrics[fold] = eval_indices(rows, test, test_pred, gate, keep_bias, valid_only=valid_only)
        fold_metrics[fold]["gate"] = gate
        fold_metrics[fold]["keep_bias"] = keep_bias

    all_indices = [idx for f in range(4) for idx in folds.get(f, [])]
    valid = sum(1 for i in all_indices if rows[i].get("valid"))
    mean_miou = float(np.mean([fold_metrics[f]["miou"] for f in range(4)]))
    mean_dsc = float(np.mean([fold_metrics[f]["dsc"] for f in range(4)]))
    return {
        "Benchmark": benchmark,
        "Dataset": dataset,
        "Method": method,
        "Fold-0 mIoU": fold_metrics[0]["miou"] * 100,
        "Fold-0 DSC": fold_metrics[0]["dsc"] * 100,
        "Fold-1 mIoU": fold_metrics[1]["miou"] * 100,
        "Fold-1 DSC": fold_metrics[1]["dsc"] * 100,
        "Fold-2 mIoU": fold_metrics[2]["miou"] * 100,
        "Fold-2 DSC": fold_metrics[2]["dsc"] * 100,
        "Fold-3 mIoU": fold_metrics[3]["miou"] * 100,
        "Fold-3 DSC": fold_metrics[3]["dsc"] * 100,
        "Mean mIoU": mean_miou * 100,
        "Mean DSC": mean_dsc * 100,
        "Samples": valid if valid_only else len(all_indices),
        "Valid": valid,
        "unknown_classes": dict(unknown),
        "fold_details": fold_metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voc-rows", type=Path)
    parser.add_argument("--fss-rows", type=Path)
    parser.add_argument("--coco-rows", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--valid-only", action="store_true")
    args = parser.parse_args()

    results = []
    if args.voc_rows:
        rows = load_rows(args.voc_rows)
        suffix = "-valid" if args.valid_only else "-all"
        results.append(summarize_benchmark(rows, pascal_fold_map(), "PASCAL-5i", "VOC2012", "SkillSAM" + suffix, args.valid_only))
    if args.fss_rows:
        # FSS is not the same benchmark as PASCAL-5i; this is a class-balanced 4-fold internal table.
        rows = load_rows(args.fss_rows)
        classes = sorted({norm_class(r.get("class_name", "")) for r in rows})
        fold_map = {c: i % 4 for i, c in enumerate(classes)}
        suffix = "-valid" if args.valid_only else "-all"
        results.append(summarize_benchmark(rows, fold_map, "FSS-4fold", "FSS", "SkillSAM" + suffix, args.valid_only))
    if args.coco_rows:
        rows = load_rows(args.coco_rows)
        suffix = "-valid" if args.valid_only else "-all"
        results.append(summarize_benchmark(rows, coco_fold_map(), "COCO-20i", "coco9k_80", "SkillSAM" + suffix, args.valid_only))

    args.out.mkdir(parents=True, exist_ok=True)
    json_path = args.out / "skillsam_benchmark_fold_table.json"
    csv_path = args.out / "skillsam_benchmark_fold_table.csv"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    cols = [
        "Benchmark", "Dataset", "Method",
        "Fold-0 mIoU", "Fold-0 DSC", "Fold-1 mIoU", "Fold-1 DSC",
        "Fold-2 mIoU", "Fold-2 DSC", "Fold-3 mIoU", "Fold-3 DSC",
        "Mean mIoU", "Mean DSC", "Samples", "Valid",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in results:
            writer.writerow({k: row[k] for k in cols})
    print(json.dumps([{k: r[k] for k in cols} for r in results], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
