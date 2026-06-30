from __future__ import annotations

from pathlib import Path
import json

import numpy as np
from PIL import Image

from experiments.build_prompt_trajectory_dataset import build_dataset_from_samples
from instruction_focus_sam.real_samples import SegmentationSample
from instruction_focus_sam.sam_executor import MockSamExecutor


class StubTextEncoder:
    def encode(self, instruction: str) -> np.ndarray:
        return np.asarray([1.0, 0.0], dtype=np.float32)


class StubDenseExtractor:
    def extract(self, image: np.ndarray) -> np.ndarray:
        dense = np.zeros((8, 8, 2), dtype=np.float32)
        dense[..., 0] = 1.0
        dense[2:5, 3:6, 1] = 3.0
        return dense


class RecordingSamExecutor(MockSamExecutor):
    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    def segment(self, image: np.ndarray, prompt):
        self.calls += 1
        return super().segment(image, prompt)


def test_build_dataset_from_samples_writes_case_and_trial_rows(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()

    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[..., 1] = 80
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[16:40, 20:44] = 255

    image_path = image_dir / "sample.jpg"
    mask_path = mask_dir / "sample.jpg"
    Image.fromarray(image).save(image_path)
    Image.fromarray(mask).save(mask_path)

    output_dir = tmp_path / "output"
    samples = [SegmentationSample(image_path=image_path, mask_path=mask_path, instruction="a polyp", sample_id="sample")]

    build_dataset_from_samples(
        samples=samples,
        out_dir=output_dir,
        text_encoder=StubTextEncoder(),
        dense_extractor=StubDenseExtractor(),
        sam_executor=MockSamExecutor(),
        visualize_count=1,
    )

    cases_path = output_dir / "cases.jsonl"
    trials_path = output_dir / "trials.jsonl"
    summary_path = output_dir / "summary.csv"

    assert cases_path.exists()
    assert trials_path.exists()
    assert summary_path.exists()
    assert "sample__category__a_polyp" in cases_path.read_text(encoding="utf-8")
    trial_text = trials_path.read_text(encoding="utf-8")
    assert "point_center" in trial_text
    assert "box_wrong" in trial_text


def test_build_dataset_from_samples_resume_skips_existing_cases(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()

    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[..., 2] = 120
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[8:36, 18:46] = 255

    image_path = image_dir / "sample.jpg"
    mask_path = mask_dir / "sample.jpg"
    Image.fromarray(image).save(image_path)
    Image.fromarray(mask).save(mask_path)

    output_dir = tmp_path / "output"
    samples = [SegmentationSample(image_path=image_path, mask_path=mask_path, instruction="a polyp", sample_id="sample")]

    build_dataset_from_samples(
        samples=samples,
        out_dir=output_dir,
        text_encoder=StubTextEncoder(),
        dense_extractor=StubDenseExtractor(),
        sam_executor=MockSamExecutor(),
        visualize_count=0,
        resume=False,
    )
    build_dataset_from_samples(
        samples=samples,
        out_dir=output_dir,
        text_encoder=StubTextEncoder(),
        dense_extractor=StubDenseExtractor(),
        sam_executor=MockSamExecutor(),
        visualize_count=0,
        resume=True,
    )

    case_lines = [line for line in (output_dir / "cases.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    summary_lines = [line for line in (output_dir / "summary.csv").read_text(encoding="utf-8").splitlines() if line.strip()]

    assert len(case_lines) == 3
    assert len(summary_lines) == 4
    assert json.loads(case_lines[0])["image_id"] == "sample"


def test_build_dataset_from_samples_uses_cpu_fallback_executor_for_large_images(tmp_path: Path) -> None:
    image_dir = tmp_path / "images"
    mask_dir = tmp_path / "masks"
    image_dir.mkdir()
    mask_dir.mkdir()

    image = np.zeros((64, 128, 3), dtype=np.uint8)
    mask = np.zeros((64, 128), dtype=np.uint8)
    mask[8:36, 18:46] = 255

    image_path = image_dir / "sample.jpg"
    mask_path = mask_dir / "sample.jpg"
    Image.fromarray(image).save(image_path)
    Image.fromarray(mask).save(mask_path)

    output_dir = tmp_path / "output"
    samples = [SegmentationSample(image_path=image_path, mask_path=mask_path, instruction="a polyp", sample_id="sample")]
    gpu_executor = RecordingSamExecutor()
    cpu_executor = RecordingSamExecutor()

    build_dataset_from_samples(
        samples=samples,
        out_dir=output_dir,
        text_encoder=StubTextEncoder(),
        dense_extractor=StubDenseExtractor(),
        sam_executor=gpu_executor,
        sam_executor_cpu=cpu_executor,
        sam_cpu_fallback_max_side=100,
        visualize_count=0,
    )

    assert gpu_executor.calls == 0
    assert cpu_executor.calls == 54
