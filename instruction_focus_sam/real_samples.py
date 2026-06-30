from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class SegmentationSample:
    image_path: Path
    mask_path: Path | None
    instruction: str
    sample_id: str
    dataset_name: str = ""
    target_class: str = ""
    class_mask_path: Path | None = None
    object_id: int | None = None


def find_kvasir_sample(root: Path, instruction: str = "polyp") -> SegmentationSample:
    samples = find_kvasir_samples(root, max_samples=1, instruction=instruction)
    if not samples:
        raise FileNotFoundError(f"no Kvasir image/mask pair found under {root}")
    return samples[0]


def find_kvasir_samples(
    root: Path,
    max_samples: int,
    instruction: str = "polyp",
    start_index: int = 0,
) -> list[SegmentationSample]:
    return _find_paired_samples(
        image_dir=root / "images",
        mask_dir=root / "masks",
        image_glob="*.jpg",
        mask_suffix=".jpg",
        max_samples=max_samples,
        instruction=instruction,
        start_index=start_index,
        dataset_name="kvasir",
    )


def find_isic_raw_samples(
    root: Path,
    max_samples: int,
    instruction: str = "lesion",
    start_index: int = 0,
) -> list[SegmentationSample]:
    return _find_paired_samples(
        image_dir=root / "target_images",
        mask_dir=root / "target_masks",
        image_glob="*.jpg",
        mask_suffix=".png",
        max_samples=max_samples,
        instruction=instruction,
        start_index=start_index,
        dataset_name="isic_raw",
    )


def find_isic_eval_samples(
    root: Path,
    max_samples: int,
    instruction: str = "lesion",
    start_index: int = 0,
) -> list[SegmentationSample]:
    return _find_paired_samples(
        image_dir=root / "JPEGImages",
        mask_dir=root / "SegmentationClass",
        image_glob="*.jpg",
        mask_suffix=".png",
        max_samples=max_samples,
        instruction=instruction,
        start_index=start_index,
        dataset_name="isic_eval",
    )


VOC_CLASS_NAMES: dict[int, str] = {
    1: "aeroplane",
    2: "bicycle",
    3: "bird",
    4: "boat",
    5: "bottle",
    6: "bus",
    7: "car",
    8: "cat",
    9: "chair",
    10: "cow",
    11: "diningtable",
    12: "dog",
    13: "horse",
    14: "motorbike",
    15: "person",
    16: "pottedplant",
    17: "sheep",
    18: "sofa",
    19: "train",
    20: "tvmonitor",
}


def find_voc_segmentation_samples(
    root: Path,
    split: str,
    max_samples: int,
    start_index: int = 0,
) -> list[SegmentationSample]:
    object_dir = root / "SegmentationObject"
    split_dir = root / "ImageSets" / "Segmentation"
    if not object_dir.exists() or not split_dir.exists():
        return _find_voc_class_subset_samples(root, max_samples=max_samples, start_index=start_index)
    split_path = root / "ImageSets" / "Segmentation" / f"{split}.txt"
    if not split_path.exists():
        raise FileNotFoundError(f"VOC split file not found: {split_path}")
    sample_ids = [line.strip() for line in split_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    samples: list[SegmentationSample] = []
    for sample_id in sample_ids[start_index:]:
        image_path = root / "JPEGImages" / f"{sample_id}.jpg"
        object_mask_path = root / "SegmentationObject" / f"{sample_id}.png"
        class_mask_path = root / "SegmentationClass" / f"{sample_id}.png"
        if not image_path.exists() or not object_mask_path.exists() or not class_mask_path.exists():
            continue
        object_id, class_id = _select_voc_target_instance(object_mask_path, class_mask_path)
        if object_id is None or class_id is None:
            continue
        target_class = VOC_CLASS_NAMES.get(class_id, "")
        if not target_class:
            continue
        samples.append(
            SegmentationSample(
                image_path=image_path,
                mask_path=object_mask_path,
                instruction=f"a {target_class}",
                sample_id=sample_id,
                dataset_name="voc",
                target_class=target_class,
                class_mask_path=class_mask_path,
                object_id=object_id,
            )
        )
        if len(samples) >= max_samples:
            break
    return samples


def _find_voc_class_subset_samples(root: Path, max_samples: int, start_index: int) -> list[SegmentationSample]:
    image_dir = root / "JPEGImages"
    class_dir = root / "SegmentationClass"
    samples: list[SegmentationSample] = []
    paired_paths = [
        image_path
        for image_path in sorted(image_dir.glob("*.jpg"))
        if (class_dir / f"{image_path.stem}.png").exists()
    ]
    for image_path in paired_paths[start_index:]:
        class_mask_path = class_dir / f"{image_path.stem}.png"
        target_class = _infer_voc_class_from_name_or_mask(image_path.stem, class_mask_path)
        if not target_class:
            continue
        samples.append(
            SegmentationSample(
                image_path=image_path,
                mask_path=class_mask_path,
                instruction=f"a {target_class}",
                sample_id=image_path.stem,
                dataset_name="voc",
                target_class=target_class,
                class_mask_path=class_mask_path,
            )
        )
        if len(samples) >= max_samples:
            break
    return samples


def _find_paired_samples(
    *,
    image_dir: Path,
    mask_dir: Path,
    image_glob: str,
    mask_suffix: str,
    max_samples: int,
    instruction: str,
    start_index: int,
    dataset_name: str,
) -> list[SegmentationSample]:
    samples: list[SegmentationSample] = []
    paired_paths = [
        image_path
        for image_path in sorted(image_dir.glob(image_glob))
        if (mask_dir / f"{image_path.stem}{mask_suffix}").exists()
    ]
    for image_path in paired_paths[start_index:]:
        mask_path = mask_dir / f"{image_path.stem}{mask_suffix}"
        samples.append(
            SegmentationSample(
                image_path=image_path,
                mask_path=mask_path,
                instruction=instruction,
                sample_id=image_path.stem,
                dataset_name=dataset_name,
            )
        )
        if len(samples) >= max_samples:
            break
    return samples


def load_rgb_image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def load_binary_mask(path: Path, threshold: int = 127) -> np.ndarray:
    mask = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    return mask > int(threshold)


def load_sample_mask(sample: SegmentationSample, threshold: int = 127) -> np.ndarray:
    if sample.mask_path is None:
        raise FileNotFoundError(f"sample {sample.sample_id} does not define a mask path")
    if sample.dataset_name == "voc":
        if sample.object_id is None and sample.class_mask_path is not None:
            class_mask = np.asarray(Image.open(sample.class_mask_path), dtype=np.uint8)
            class_id = _infer_voc_class_id_from_name(sample.target_class)
            if class_id is None:
                raise ValueError(f"VOC sample {sample.sample_id} is missing a valid class id for {sample.target_class}")
            return class_mask == int(class_id)
        if sample.object_id is None:
            raise ValueError(f"VOC sample {sample.sample_id} is missing object_id")
        object_mask = np.asarray(Image.open(sample.mask_path), dtype=np.uint8)
        return object_mask == int(sample.object_id)
    return load_binary_mask(sample.mask_path, threshold=threshold)


def _select_voc_target_instance(object_mask_path: Path, class_mask_path: Path) -> tuple[int | None, int | None]:
    object_mask = np.asarray(Image.open(object_mask_path), dtype=np.uint8)
    class_mask = np.asarray(Image.open(class_mask_path), dtype=np.uint8)
    candidate_ids = [int(value) for value in np.unique(object_mask) if int(value) not in (0, 255)]
    best_pair: tuple[int | None, int | None] = (None, None)
    best_area = -1
    for object_id in candidate_ids:
        region = object_mask == object_id
        area = int(np.count_nonzero(region))
        if area <= 0:
            continue
        class_values = class_mask[region]
        class_values = class_values[(class_values != 0) & (class_values != 255)]
        if class_values.size == 0:
            continue
        class_id = int(np.bincount(class_values).argmax())
        if class_id not in VOC_CLASS_NAMES:
            continue
        if area > best_area:
            best_area = area
            best_pair = (object_id, class_id)
    return best_pair


def _infer_voc_class_from_name_or_mask(stem: str, class_mask_path: Path) -> str:
    suffix = stem.split("_")[-1]
    if suffix in VOC_CLASS_NAMES.values():
        return suffix
    class_mask = np.asarray(Image.open(class_mask_path), dtype=np.uint8)
    values = [int(value) for value in np.unique(class_mask) if int(value) not in (0, 255)]
    if len(values) == 1 and values[0] in VOC_CLASS_NAMES:
        return VOC_CLASS_NAMES[values[0]]
    return ""


def _infer_voc_class_id_from_name(target_class: str) -> int | None:
    for class_id, class_name in VOC_CLASS_NAMES.items():
        if class_name == target_class:
            return class_id
    return None
