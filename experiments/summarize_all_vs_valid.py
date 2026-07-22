from __future__ import annotations

import csv
import json
from pathlib import Path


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


ALIASES = {
    "diningtable": "dining table",
    "pottedplant": "potted plant",
    "tvmonitor": "tv monitor",
}


def norm_class(name: str) -> str:
    normalized = str(name).replace("_", " ").strip().lower()
    return ALIASES.get(normalized, normalized)


def dsc_from_iou(iou: float) -> float:
    return 0.0 if iou <= 0 else 2.0 * iou / (1.0 + iou)


def load_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def policy_iou(row: dict, policy: str) -> float:
    if row.get("valid") and row.get("policies", {}).get(policy):
        return float(row["policies"][policy]["iou"])
    return float(row.get("r1_iou", 0.0))


def summarize(rows: list[dict], fold_map: dict[str, int], benchmark: str, dataset: str, policy: str, valid_only: bool) -> dict:
    out = {
        "Benchmark": benchmark,
        "Dataset": dataset,
        "Method": f"SkillSAM-{policy}-{'valid' if valid_only else 'all'}",
    }
    fold_miou = []
    fold_dsc = []
    sample_total = 0
    valid_total = 0
    for fold in range(4):
        values = []
        for row in rows:
            cls = norm_class(row.get("class_name", ""))
            if fold_map.get(cls) != fold:
                continue
            if valid_only and not row.get("valid"):
                continue
            values.append(policy_iou(row, policy))
            valid_total += int(bool(row.get("valid")))
        sample_total += len(values)
        miou = sum(values) / len(values) if values else 0.0
        dsc = sum(dsc_from_iou(value) for value in values) / len(values) if values else 0.0
        out[f"Fold-{fold} mIoU"] = miou * 100
        out[f"Fold-{fold} DSC"] = dsc * 100
        fold_miou.append(miou)
        fold_dsc.append(dsc)
    out["Mean mIoU"] = sum(fold_miou) / 4 * 100
    out["Mean DSC"] = sum(fold_dsc) / 4 * 100
    out["Samples"] = sample_total
    out["Valid"] = sample_total if valid_only else valid_total
    return out


def main() -> None:
    voc_rows = load_rows(Path("outputs/voc_full_clean_r2_trainval4318_20260722/rows.jsonl"))
    coco_rows = load_rows(Path("outputs/coco9k80_clean_relocalize_r2_full24630_20260721/rows.jsonl"))
    pascal_fold_map = {name: index // 5 for index, name in enumerate(PASCAL_CLASSES)}
    coco_fold_map = {name: index % 4 for index, name in enumerate(COCO_CLASSES)}

    results = []
    for valid_only in (False, True):
        for policy in ("keep", "sam_score_gate", "deployable_oracle"):
            results.append(summarize(voc_rows, pascal_fold_map, "PASCAL-5i", "VOC2012", policy, valid_only))
            results.append(summarize(coco_rows, coco_fold_map, "COCO-20i", "coco9k_80", policy, valid_only))

    out_dir = Path("outputs/skillsam_all_vs_valid_policy_tables_20260722")
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = [
        "Benchmark", "Dataset", "Method",
        "Fold-0 mIoU", "Fold-0 DSC", "Fold-1 mIoU", "Fold-1 DSC",
        "Fold-2 mIoU", "Fold-2 DSC", "Fold-3 mIoU", "Fold-3 DSC",
        "Mean mIoU", "Mean DSC", "Samples", "Valid",
    ]
    (out_dir / "policy_all_vs_valid.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with (out_dir / "policy_all_vs_valid.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols)
        writer.writeheader()
        for row in results:
            writer.writerow({key: row[key] for key in cols})
    print(json.dumps([{key: row[key] for key in cols} for row in results], indent=2))


if __name__ == "__main__":
    main()
