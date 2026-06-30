from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from instruction_focus_sam.alignment_training import (
    optimize_target_vector,
    projector_from_target_vector,
    resize_mask_to_feature_grid,
    save_projector_npz,
)
from instruction_focus_sam.focus import build_focus_map
from instruction_focus_sam.local_models import LocalModelRegistry
from instruction_focus_sam.model_adapters import (
    DinoV3DenseFeatureExtractorConfig,
    OpenClipTextEncoder,
    OpenClipTextEncoderConfig,
    TimmDinoV3DenseFeatureExtractor,
)
from instruction_focus_sam.real_samples import find_kvasir_samples, load_binary_mask, load_rgb_image


DEFAULT_KVASIR_ROOT = Path("C:/Users/10084/Desktop/skill-sam-agent/data/kvasir_seg_raw/Kvasir-SEG")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kvasir-root", type=Path, default=DEFAULT_KVASIR_ROOT)
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--instruction", default="polyp")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--lambda-sparse", type=float, default=0.01)
    parser.add_argument("--lambda-area", type=float, default=0.05)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--margin", type=float, default=0.2)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs" / "kvasir_alignment_training")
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

    dense_maps = []
    mask_targets = []
    baseline_focus_means = []
    text_embedding = text_encoder.encode(args.instruction)
    for sample in samples:
        image = load_rgb_image(sample.image_path)
        mask = load_binary_mask(sample.mask_path)
        dense = dino_extractor.extract(image)
        target = resize_mask_to_feature_grid(mask, grid_shape=dense.shape[:2])
        dense_maps.append(dense)
        mask_targets.append(target)
        baseline_direction = text_embedding[: dense.shape[-1]]
        baseline_focus_means.append(float(build_focus_map(dense, baseline_direction).mean()))
        print(json.dumps({"sample_id": sample.sample_id, "target_mean": float(target.mean())}, ensure_ascii=False))

    target_vector, optimization_summary = optimize_target_vector(
        dense_maps,
        mask_targets,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        lambda_sparse=args.lambda_sparse,
        lambda_area=args.lambda_area,
        threshold=args.threshold,
        temperature=args.temperature,
        margin=args.margin,
        device=args.device,
    )
    projector = projector_from_target_vector(text_embedding, target_vector)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    projector_path = args.out_dir / "clip_to_dino_projector.npz"
    save_projector_npz(projector_path, projector)

    trained_focus_means = [
        float(build_focus_map(dense, projector.project(text_embedding)).mean())
        for dense in dense_maps
    ]
    summary = {
        "sample_count": len(samples),
        "start_index": args.start_index,
        "instruction": args.instruction,
        "projector_path": str(projector_path),
        "target_vector_dim": int(target_vector.shape[0]),
        "mean_baseline_focus_value": float(sum(baseline_focus_means) / len(baseline_focus_means)),
        "mean_trained_focus_value": float(sum(trained_focus_means) / len(trained_focus_means)),
        "mean_target_area_ratio_on_feature_grid": float(sum(float(target.mean()) for target in mask_targets) / len(mask_targets)),
        "epochs": int(args.epochs),
        "learning_rate": float(args.learning_rate),
        "lambda_sparse": float(args.lambda_sparse),
        "lambda_area": float(args.lambda_area),
        "threshold": float(args.threshold),
        "temperature": float(args.temperature),
        "margin": float(args.margin),
        **optimization_summary,
    }
    summary_path = args.out_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
