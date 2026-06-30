from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.run_qwen_full_evaluation import evaluate_datasets_with_manager
from instruction_focus_sam.qwen_manager import QwenManager, StaticQwenBackend
from instruction_focus_sam.real_samples import SegmentationSample
from instruction_focus_sam.sam_executor import MockSamExecutor


class _FakeTextEncoder:
    def encode(self, instruction: str) -> np.ndarray:
        if "person" in instruction:
            return np.asarray([0.2, 1.0], dtype=np.float32)
        return np.asarray([1.0, 0.2], dtype=np.float32)


class _FakeDenseExtractor:
    def extract(self, image: np.ndarray) -> np.ndarray:
        dense = np.zeros((4, 4, 2), dtype=np.float32)
        dense[:2, :2, 0] = 1.0
        dense[2:, 2:, 1] = 1.0
        return dense


def test_evaluate_datasets_with_manager_writes_per_dataset_and_overall_summary(tmp_path: Path) -> None:
    kvasir_sample = _make_sample(tmp_path, dataset_name="kvasir", sample_id="k1", instruction="a polyp")
    voc_sample = _make_sample(tmp_path, dataset_name="voc", sample_id="v1", instruction="a person")
    manager = QwenManager(backend=StaticQwenBackend('{"action":"point"}'))

    summary = evaluate_datasets_with_manager(
        dataset_samples={
            "kvasir": [kvasir_sample],
            "voc": [voc_sample],
        },
        out_dir=tmp_path / "outputs",
        text_encoder=_FakeTextEncoder(),
        dense_extractor=_FakeDenseExtractor(),
        sam_executor=MockSamExecutor(),
        manager=manager,
        projector=None,
        visualize_count=0,
    )

    assert summary["dataset_order"] == ["kvasir", "voc"]
    assert (tmp_path / "outputs" / "kvasir" / "rows.jsonl").exists()
    assert (tmp_path / "outputs" / "kvasir" / "summary.json").exists()
    assert (tmp_path / "outputs" / "voc" / "rows.jsonl").exists()
    assert (tmp_path / "outputs" / "all_datasets_summary.json").exists()

    overall = json.loads((tmp_path / "outputs" / "all_datasets_summary.json").read_text(encoding="utf-8"))
    assert overall["datasets"]["kvasir"]["sample_count"] == 1
    assert overall["datasets"]["voc"]["sample_count"] == 1
    assert overall["total_sample_count"] == 2


def _make_sample(tmp_path: Path, *, dataset_name: str, sample_id: str, instruction: str) -> SegmentationSample:
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    image[:8, :8, :] = 255
    mask = np.zeros((16, 16), dtype=np.uint8)
    class_mask_path = None
    if dataset_name == "voc":
        mask[:8, :8] = 15
        class_mask_path = tmp_path / f"{sample_id}_class_mask.png"
    else:
        mask[:8, :8] = 255

    image_path = tmp_path / f"{sample_id}.png"
    mask_path = tmp_path / f"{sample_id}_mask.png"
    Image.fromarray(image).save(image_path)
    Image.fromarray(mask).save(mask_path)
    if class_mask_path is not None:
        Image.fromarray(mask).save(class_mask_path)

    return SegmentationSample(
        image_path=image_path,
        mask_path=mask_path,
        instruction=instruction,
        sample_id=sample_id,
        dataset_name=dataset_name,
        target_class=instruction.split()[-1],
        class_mask_path=class_mask_path,
    )
