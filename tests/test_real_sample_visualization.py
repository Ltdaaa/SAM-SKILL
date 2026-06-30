from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from instruction_focus_sam.prompt_skills import Prompt
from instruction_focus_sam.real_samples import (
    find_isic_eval_samples,
    find_isic_raw_samples,
    find_kvasir_sample,
    find_kvasir_samples,
    load_rgb_image,
    load_binary_mask,
)
from instruction_focus_sam.visualization import save_probe_visualization


def test_find_kvasir_sample_pairs_image_and_mask(tmp_path: Path) -> None:
    root = tmp_path / "Kvasir-SEG"
    image_dir = root / "images"
    mask_dir = root / "masks"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    Image.new("RGB", (8, 6), color=(10, 20, 30)).save(image_dir / "sample.jpg")
    Image.new("L", (8, 6), color=255).save(mask_dir / "sample.jpg")

    sample = find_kvasir_sample(root)

    assert sample.image_path == image_dir / "sample.jpg"
    assert sample.mask_path == mask_dir / "sample.jpg"
    assert sample.instruction == "polyp"


def test_find_kvasir_samples_respects_limit_and_sorted_pairs(tmp_path: Path) -> None:
    root = tmp_path / "Kvasir-SEG"
    image_dir = root / "images"
    mask_dir = root / "masks"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    for name in ("b.jpg", "a.jpg", "c.jpg"):
        Image.new("RGB", (8, 6)).save(image_dir / name)
        Image.new("L", (8, 6), color=255).save(mask_dir / name)

    samples = find_kvasir_samples(root, max_samples=2, instruction="polyp lesion")

    assert [sample.sample_id for sample in samples] == ["a", "b"]
    assert [sample.instruction for sample in samples] == ["polyp lesion", "polyp lesion"]


def test_find_kvasir_samples_supports_start_index(tmp_path: Path) -> None:
    root = tmp_path / "Kvasir-SEG"
    image_dir = root / "images"
    mask_dir = root / "masks"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"):
        Image.new("RGB", (8, 6)).save(image_dir / name)
        Image.new("L", (8, 6), color=255).save(mask_dir / name)

    samples = find_kvasir_samples(root, max_samples=2, start_index=1)

    assert [sample.sample_id for sample in samples] == ["b", "c"]


def test_find_isic_raw_samples_pairs_target_images_and_masks(tmp_path: Path) -> None:
    root = tmp_path / "isic_raw"
    image_dir = root / "target_images"
    mask_dir = root / "target_masks"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    for stem in ("ISIC_001", "ISIC_002"):
        Image.new("RGB", (8, 6)).save(image_dir / f"{stem}.jpg")
        Image.new("L", (8, 6), color=255).save(mask_dir / f"{stem}.png")

    samples = find_isic_raw_samples(root, max_samples=2, instruction="lesion")

    assert [sample.sample_id for sample in samples] == ["ISIC_001", "ISIC_002"]
    assert samples[0].mask_path == mask_dir / "ISIC_001.png"


def test_find_isic_eval_samples_pairs_jpeg_and_png(tmp_path: Path) -> None:
    root = tmp_path / "eval_dataset"
    image_dir = root / "JPEGImages"
    mask_dir = root / "SegmentationClass"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    for stem in ("ISIC_A", "ISIC_B", "ISIC_C"):
        Image.new("RGB", (8, 6)).save(image_dir / f"{stem}.jpg")
        Image.new("L", (8, 6), color=255).save(mask_dir / f"{stem}.png")

    samples = find_isic_eval_samples(root, max_samples=2, start_index=1, instruction="lesion")

    assert [sample.sample_id for sample in samples] == ["ISIC_B", "ISIC_C"]
    assert [sample.instruction for sample in samples] == ["lesion", "lesion"]


def test_load_rgb_image_and_binary_mask(tmp_path: Path) -> None:
    image_path = tmp_path / "image.jpg"
    mask_path = tmp_path / "mask.png"
    Image.new("RGB", (4, 3), color=(1, 2, 3)).save(image_path)
    Image.fromarray(np.asarray([[0, 255, 0, 255]], dtype=np.uint8).repeat(3, axis=0)).save(mask_path)

    image = load_rgb_image(image_path)
    mask = load_binary_mask(mask_path)

    assert image.shape == (3, 4, 3)
    assert image.dtype == np.uint8
    assert mask.shape == (3, 4)
    assert mask.dtype == bool
    assert int(mask.sum()) == 6


def test_save_probe_visualization_writes_png(tmp_path: Path) -> None:
    image = np.zeros((16, 16, 3), dtype=np.uint8)
    image[4:12, 4:12, :] = 180
    focus_map = np.zeros((4, 4), dtype=np.float32)
    focus_map[1:3, 1:3] = 1.0
    prompt = Prompt(kind="point_box", point=(8.0, 8.0), box=(4.0, 4.0, 12.0, 12.0))
    mask = np.zeros((16, 16), dtype=bool)
    mask[5:11, 5:11] = True
    gt_mask = np.zeros((16, 16), dtype=bool)
    gt_mask[4:12, 4:12] = True
    out_path = tmp_path / "probe.png"

    save_probe_visualization(
        image=image,
        focus_map=focus_map,
        prompt=prompt,
        predicted_mask=mask,
        gt_mask=gt_mask,
        out_path=out_path,
    )

    assert out_path.exists()
    assert Image.open(out_path).size[0] > 0
