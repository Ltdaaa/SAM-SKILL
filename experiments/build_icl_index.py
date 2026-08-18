"""离线构建检索式 ICL 的轨迹库嵌入索引。

用 CLIP 双塔编码器为轨迹库中每张图片 / 每条指令预计算嵌入，
缓存为 .npz，供线上推理的 TrajectoryLibrary 直接加载复用。

用法（服务器）：
    python experiments/build_icl_index.py \
        --trajectory-library data/voc_extended_r2_candidates_20260718/trajectories.jsonl \
        --image-root . \
        --clip-model-path <openai/clip-vit-base-patch32 本地快照路径> \
        --cache-out outputs/icl_index_voc_extended.npz
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from instruction_focus_sam.icl_retriever import RetrievalConfig, TrajectoryLibrary
from instruction_focus_sam.model_adapters import (
    TransformersClipDualEncoder,
    TransformersClipDualEncoderConfig,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory-library", type=Path, required=True)
    parser.add_argument("--clip-model-path", type=str, required=True,
                        help="openai/clip-vit-base-patch32 本地快照目录")
    parser.add_argument("--cache-out", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, default=PROJECT_ROOT,
                        help="轨迹 image_path 为相对路径时的解析根目录")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--image-weight", type=float, default=0.6)
    args = parser.parse_args()

    from instruction_focus_sam.real_samples import load_rgb_image

    library = TrajectoryLibrary.from_jsonl(
        args.trajectory_library,
        config=RetrievalConfig(top_k=args.top_k, image_weight=args.image_weight),
    )
    print(f"[index] loaded {len(library)} grouped examples", flush=True)

    encoder = TransformersClipDualEncoder(
        TransformersClipDualEncoderConfig(model_path=args.clip_model_path, device=args.device)
    )

    started = time.time()

    def _resolve(path_str: str) -> Path:
        path = Path(path_str)
        return path if path.is_absolute() else args.image_root / path

    def _image_embed(path_str: str):
        return encoder.encode_image(load_rgb_image(_resolve(path_str)))

    def _text_embed(text: str):
        return encoder.encode_text(text)

    library.build_index(
        image_embedder=_image_embed,
        text_embedder=_text_embed,
        cache_path=args.cache_out,
    )
    elapsed = time.time() - started
    print(f"[index] embeddings built for {len(library)} examples in {elapsed:.1f}s", flush=True)
    print(json.dumps({"cache": str(args.cache_out), "examples": len(library)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
