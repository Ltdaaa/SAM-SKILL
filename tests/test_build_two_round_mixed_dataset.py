from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from instruction_focus_sam.real_samples import SegmentationSample
from instruction_focus_sam.sam_executor import MockSamExecutor
from experiments.build_two_round_mixed_trajectory_dataset import build_two_round_dataset_from_samples


class StubTextEncoder:
    def encode(self, instruction: str) -> np.ndarray:
        return np.asarray([1.0, 0.0], dtype=np.float32)


class StubDenseExtractor:
    def extract(self, image: np.ndarray) -> np.ndarray:
        dense = np.zeros((8, 8, 2), dtype=np.float32)
        dense[..., 0] = 1.0
        dense[2:6, 2:6, 1] = 3.0
        return dense


def test_build_two_round_dataset_from_samples_writes_trajectory_rows(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()

    image = np.zeros((64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:40, 20:44] = 255

    image_path = image_dir / "sample.jpg"
    mask_path = mask_dir / "sample.png"
    Image.fromarray(image).save(image_path)
    Image.fromarray(mask).save(mask_path)

    samples = [
        SegmentationSample(
            image_path=image_path,
            mask_path=mask_path,
            instruction="a polyp",
            sample_id="sample",
            dataset_name="kvasir",
            target_class="polyp",
        )
    ]

    out_dir = tmp_path / "output"
    build_two_round_dataset_from_samples(
        samples=samples,
        out_dir=out_dir,
        text_encoder=StubTextEncoder(),
        dense_extractor=StubDenseExtractor(),
        sam_executor=MockSamExecutor(),
        visualize_count=1,
    )

    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "trajectories.jsonl").exists()
    assert (out_dir / "summary.csv").exists()
