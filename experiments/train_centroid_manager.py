from __future__ import annotations

import argparse
import gc
import json
from collections import Counter
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from instruction_focus_sam.action_evaluation import evaluate_prompt_actions
from instruction_focus_sam.alignment_training import load_projector_npz
from instruction_focus_sam.focus import build_focus_map, focus_statistics
from instruction_focus_sam.local_models import LocalModelRegistry
from instruction_focus_sam.manager import (
    DEFAULT_MANAGER_FEATURE_NAMES,
    CentroidManager,
    save_centroid_manager_json,
)
from instruction_focus_sam.manager_features import build_mixed_manager_features
from instruction_focus_sam.model_adapters import (
    DinoV3DenseFeatureExtractorConfig,
    OpenClipTextEncoder,
    OpenClipTextEncoderConfig,
    SamPredictorConfig,
    TimmDinoV3DenseFeatureExtractor,
    build_sam_predictor_executor,
)
from instruction_focus_sam.real_samples import find_kvasir_samples, load_binary_mask, load_rgb_image


DEFAULT_KVASIR_ROOT = Path("C:/Users/10084/Desktop/skill-sam-agent/data/kvasir_seg_raw/Kvasir-SEG")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kvasir-root", type=Path, default=DEFAULT_KVASIR_ROOT)
    parser.add_argument("--max-samples", type=int, default=1000)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--exclude-start-index", type=int, default=20)
    parser.add_argument("--exclude-count", type=int, default=5)
    parser.add_argument("--instruction", default="polyp")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--projector-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "kvasir_manager_training")
    args = parser.parse_args()

    registry = LocalModelRegistry.load(PROJECT_ROOT / "configs" / "local_models.json")
    samples = find_kvasir_samples(
        args.kvasir_root,
        max_samples=args.max_samples,
        instruction=args.instruction,
        start_index=args.start_index,
    )
    if not samples:
        raise SystemExit(f"No Kvasir samples found under {args.kvasir_root}")

    exclude_stop = args.exclude_start_index + args.exclude_count
    indexed_samples = [
        (args.start_index + offset, sample)
        for offset, sample in enumerate(samples)
        if not (args.exclude_start_index <= args.start_index + offset < exclude_stop)
    ]
    if not indexed_samples:
        raise SystemExit("No samples available for centroid manager training after exclusions")

    text_encoder = OpenClipTextEncoder(
        OpenClipTextEncoderConfig(
            pretrained="laion2b_s34b_b79k",
            checkpoint_path=str(registry.require("open_clip_vit_b32_laion2b").resolve(PROJECT_ROOT)),
            device=args.device,
        )
    )
    dino_extractor = TimmDinoV3DenseFeatureExtractor(
        DinoV3DenseFeatureExtractorConfig(
            pretrained=False,
            checkpoint_path=str(registry.require("dinov3_vit_small").resolve(PROJECT_ROOT)),
            device=args.device,
            image_size=224,
        )
    )
    sam_executor = build_sam_predictor_executor(
        SamPredictorConfig(
            checkpoint_path=str(registry.require("sam_vit_b").resolve(PROJECT_ROOT)),
            model_type="vit_b",
            device=args.device,
        )
    )
    projector = load_projector_npz(args.projector_path)
    text_embedding = text_encoder.encode(args.instruction)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = args.out_dir / "centroid_manager.json"
    rows_path = args.out_dir / "rows.jsonl"
    summary_path = args.out_dir / "summary.json"

    feature_rows: list[dict[str, float]] = []
    labels: list[str] = []
    label_counts: Counter[str] = Counter()
    with rows_path.open("w", encoding="utf-8") as handle:
        for iteration, (global_index, sample) in enumerate(indexed_samples, start=1):
            image = load_rgb_image(sample.image_path)
            gt_mask = load_binary_mask(sample.mask_path)
            dense = dino_extractor.extract(image)
            projected_text = projector.project(text_embedding)
            focus_map = build_focus_map(dense, projected_text)
            focus_features = focus_statistics(focus_map)
            manager_features = build_mixed_manager_features(dense, focus_map)
            action_report = evaluate_prompt_actions(image, focus_map, gt_mask, sam_executor)
            feature_rows.append({name: float(manager_features.get(name, 0.0)) for name in DEFAULT_MANAGER_FEATURE_NAMES})
            labels.append(action_report.oracle_action)
            label_counts[action_report.oracle_action] += 1

            preview = {
                "global_index": global_index,
                "sample_id": sample.sample_id,
                "oracle_action": action_report.oracle_action,
                "focus_features": focus_features,
                "manager_features": {name: float(manager_features.get(name, 0.0)) for name in DEFAULT_MANAGER_FEATURE_NAMES},
            }
            handle.write(json.dumps(preview, ensure_ascii=False) + "\n")
            if iteration == 1 or iteration % 50 == 0 or iteration == len(indexed_samples):
                print(
                    json.dumps(
                        {
                            "processed": iteration,
                            "total": len(indexed_samples),
                            "sample_id": sample.sample_id,
                            "oracle_action": action_report.oracle_action,
                        },
                        ensure_ascii=False,
                    )
                )

            del image, gt_mask, dense, projected_text, focus_map, focus_features, manager_features, action_report, preview
            if iteration % 25 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    manager = CentroidManager(DEFAULT_MANAGER_FEATURE_NAMES).fit(feature_rows, labels)

    save_centroid_manager_json(artifact_path, manager)
    summary = {
        "sample_count": len(feature_rows),
        "excluded_count": len(samples) - len(feature_rows),
        "start_index": args.start_index,
        "max_samples": args.max_samples,
        "exclude_start_index": args.exclude_start_index,
        "exclude_count": args.exclude_count,
        "instruction": args.instruction,
        "projector_path": str(args.projector_path),
        "artifact_path": str(artifact_path),
        "feature_names": list(DEFAULT_MANAGER_FEATURE_NAMES),
        "label_counts": dict(label_counts),
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"summary_path": str(summary_path), **summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
