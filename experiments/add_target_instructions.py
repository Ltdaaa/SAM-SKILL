from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path


def instruction_for(row: dict) -> tuple[str, str]:
    domain = str(row.get("dataset_name", "unknown")).strip().lower()
    if domain == "kvasir":
        return "segment the polyp", "polyp"
    if domain in {"isic", "isic_raw"}:
        # The generated ISIC records inherited the Kvasir "polyp" template.
        return "segment the skin lesion", "skin lesion"
    if domain == "voc":
        target = str(row.get("target_class") or "").strip()
        if not target:
            text = str(row.get("text_instruction") or "").strip()
            target = text.removeprefix("a ").removeprefix("an ").strip()
        if not target:
            raise ValueError(f"VOC row has no target class: {row.get('trajectory_id')}")
        return f"segment the {target}", target
    raise ValueError(f"unsupported dataset domain: {domain}")


def process(path: Path, backup: bool) -> Counter:
    backup_path = path.with_suffix(path.suffix + ".before_instruction")
    if backup and not backup_path.exists():
        shutil.copy2(path, backup_path)

    tmp_path = path.with_suffix(path.suffix + ".instruction_tmp")
    counts: Counter = Counter()
    with path.open("r", encoding="utf-8") as source, tmp_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as target:
        for line_number, line in enumerate(source, start=1):
            row = json.loads(line)
            instruction, target_class = instruction_for(row)
            row["instruction"] = instruction
            # Keep legacy readers aligned with the canonical instruction field.
            row["text_instruction"] = instruction
            row["target_class"] = target_class
            target.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            counts[(row["dataset_name"], instruction)] += 1
    tmp_path.replace(path)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--no-backup", action="store_true")
    args = parser.parse_args()
    total = Counter()
    for path in args.paths:
        counts = process(path, backup=not args.no_backup)
        total.update(counts)
        print(f"updated {path}")
        for key, value in sorted(counts.items()):
            print(f"  {key[0]} | {key[1]} | {value}")
    print(f"total_rows={sum(total.values())}")


if __name__ == "__main__":
    main()
