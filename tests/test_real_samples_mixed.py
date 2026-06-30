from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from instruction_focus_sam.real_samples import find_voc_segmentation_samples, load_sample_mask


def test_find_voc_segmentation_samples_reads_image_mask_and_class_text(tmp_path: Path) -> None:
    root = tmp_path / "VOCdevkit" / "VOC2012"
    (root / "JPEGImages").mkdir(parents=True)
    (root / "SegmentationObject").mkdir(parents=True)
    (root / "SegmentationClass").mkdir(parents=True)
    (root / "ImageSets" / "Segmentation").mkdir(parents=True)
    (root / "ImageSets" / "Segmentation" / "train.txt").write_text("sample_1\n", encoding="utf-8")

    Image.new("RGB", (8, 6), color=(10, 20, 30)).save(root / "JPEGImages" / "sample_1.jpg")
    object_mask = np.zeros((6, 8), dtype=np.uint8)
    object_mask[1:5, 2:7] = 1
    Image.fromarray(object_mask).save(root / "SegmentationObject" / "sample_1.png")
    class_mask = np.zeros((6, 8), dtype=np.uint8)
    class_mask[1:5, 2:7] = 12
    Image.fromarray(class_mask).save(root / "SegmentationClass" / "sample_1.png")

    samples = find_voc_segmentation_samples(root, split="train", max_samples=10, start_index=0)

    assert len(samples) == 1
    assert samples[0].sample_id == "sample_1"
    assert samples[0].instruction == "a dog"
    assert samples[0].target_class == "dog"
    assert samples[0].dataset_name == "voc"
    assert samples[0].object_id == 1


def test_load_sample_mask_reads_selected_voc_instance(tmp_path: Path) -> None:
    root = tmp_path / "VOCdevkit" / "VOC2012"
    (root / "JPEGImages").mkdir(parents=True)
    (root / "SegmentationObject").mkdir(parents=True)
    (root / "SegmentationClass").mkdir(parents=True)
    (root / "ImageSets" / "Segmentation").mkdir(parents=True)
    (root / "ImageSets" / "Segmentation" / "train.txt").write_text("sample_2\n", encoding="utf-8")

    Image.new("RGB", (8, 6), color=(10, 20, 30)).save(root / "JPEGImages" / "sample_2.jpg")
    object_mask = np.zeros((6, 8), dtype=np.uint8)
    object_mask[1:5, 1:4] = 1
    object_mask[2:5, 5:7] = 2
    Image.fromarray(object_mask).save(root / "SegmentationObject" / "sample_2.png")
    class_mask = np.zeros((6, 8), dtype=np.uint8)
    class_mask[1:5, 1:4] = 15
    class_mask[2:5, 5:7] = 8
    Image.fromarray(class_mask).save(root / "SegmentationClass" / "sample_2.png")

    sample = find_voc_segmentation_samples(root, split="train", max_samples=1, start_index=0)[0]
    mask = load_sample_mask(sample)

    assert sample.target_class == "person"
    assert mask.dtype == bool
    assert int(mask.sum()) == 12


def test_find_voc_segmentation_samples_supports_class_subset_layout(tmp_path: Path) -> None:
    root = tmp_path / "voc_aug500"
    (root / "JPEGImages").mkdir(parents=True)
    (root / "SegmentationClass").mkdir(parents=True)

    Image.new("RGB", (8, 6), color=(10, 20, 30)).save(root / "JPEGImages" / "aug_0003_006004_person.jpg")
    class_mask = np.zeros((6, 8), dtype=np.uint8)
    class_mask[1:5, 2:7] = 15
    Image.fromarray(class_mask).save(root / "SegmentationClass" / "aug_0003_006004_person.png")

    samples = find_voc_segmentation_samples(root, split="train", max_samples=10, start_index=0)
    mask = load_sample_mask(samples[0])

    assert len(samples) == 1
    assert samples[0].instruction == "a person"
    assert samples[0].target_class == "person"
    assert int(mask.sum()) == 20
