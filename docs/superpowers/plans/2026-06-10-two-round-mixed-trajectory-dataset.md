# Two-Round Mixed Trajectory Dataset Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a GT-driven two-round interactive trajectory dataset generator that mixes Kvasir, ISIC, and PASCAL VOC samples and records full `round1 -> feedback -> round2 -> outcome` sequences.

**Architecture:** Keep the existing single-round dataset path intact, and add a parallel two-round pipeline. The new path will reuse the current CLIP/DINO/focus/SAM stack for round 1, add explicit feedback extraction from `GT` vs. `round1_mask`, generate a bounded set of round-2 correction prompts, rerun SAM, and serialize one full trajectory record per sequence.

**Tech Stack:** Python, NumPy, dataclasses, existing `instruction_focus_sam` modules, PIL, SciPy, pytest.

---

### Task 1: Add mixed sample discovery and class-aware text generation

**Files:**
- Modify: `instruction_focus_sam/real_samples.py`
- Create: `tests/test_real_samples_mixed.py`

- [ ] **Step 1: Write the failing tests for VOC sample discovery and class text generation**

```python
from pathlib import Path

from instruction_focus_sam.real_samples import find_voc_segmentation_samples


def test_find_voc_segmentation_samples_reads_image_mask_and_class_text(tmp_path: Path) -> None:
    root = tmp_path / "VOCdevkit" / "VOC2012"
    (root / "JPEGImages").mkdir(parents=True)
    (root / "SegmentationObject").mkdir(parents=True)
    (root / "SegmentationClass").mkdir(parents=True)
    (root / "ImageSets" / "Segmentation").mkdir(parents=True)
    (root / "ImageSets" / "Segmentation" / "train.txt").write_text("sample_1\n", encoding="utf-8")

    samples = find_voc_segmentation_samples(root, split="train", max_samples=10, start_index=0)

    assert samples[0].sample_id == "sample_1"
    assert samples[0].instruction.startswith("a ")
    assert samples[0].target_class != ""
```

- [ ] **Step 2: Run the new VOC tests and verify they fail**

Run: `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_real_samples_mixed.py -q`

Expected: FAIL with import or missing function errors for VOC sample discovery.

- [ ] **Step 3: Extend sample metadata and implement VOC discovery**

```python
@dataclass(frozen=True)
class SegmentationSample:
    image_path: Path
    mask_path: Path | None
    instruction: str
    sample_id: str
    dataset_name: str = ""
    target_class: str = ""
```

```python
def find_voc_segmentation_samples(
    root: Path,
    split: str,
    max_samples: int,
    start_index: int = 0,
) -> list[SegmentationSample]:
    # Read split ids, pair JPEGImages with SegmentationObject/SegmentationClass,
    # extract one target object per image, and emit instruction like "a dog".
```

- [ ] **Step 4: Re-run the mixed sample tests and verify they pass**

Run: `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_real_samples_mixed.py -q`

Expected: PASS.

### Task 2: Add two-round prompt and feedback data structures

**Files:**
- Create: `instruction_focus_sam/two_round_trajectory.py`
- Create: `tests/test_two_round_trajectory.py`

- [ ] **Step 1: Write the failing tests for trajectory records and feedback typing**

```python
from instruction_focus_sam.two_round_trajectory import (
    RoundStepRecord,
    TwoRoundTrajectoryRecord,
    classify_feedback,
)


def test_classify_feedback_reports_under_segmented() -> None:
    feedback = classify_feedback(missing_area_ratio=0.12, extra_area_ratio=0.01, epsilon=0.02)
    assert feedback.feedback_type == "under_segmented"
```

```python
def test_two_round_trajectory_record_captures_rounds_and_delta() -> None:
    record = TwoRoundTrajectoryRecord(
        trajectory_id="t1",
        dataset_name="kvasir",
        image_id="img1",
        text_instruction="a polyp",
        target_class="polyp",
        round1_step=RoundStepRecord(step_index=1, action_type="point", prompt_variant="point_center", prompt_params={}, sam_mask_path="m1.npy", iou=0.40, dice=0.57, mask_area_ratio=0.1),
        round2_step=RoundStepRecord(step_index=2, action_type="add_pos_point", prompt_variant="repair_missing_center", prompt_params={}, sam_mask_path="m2.npy", iou=0.71, dice=0.82, mask_area_ratio=0.15),
        feedback={"feedback_type": "under_segmented"},
        final_outcome={"delta_iou": 0.31, "outcome_tag": "improved"},
    )
    assert record.final_outcome["outcome_tag"] == "improved"
```

- [ ] **Step 2: Run the new trajectory tests and verify they fail**

Run: `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_two_round_trajectory.py -q`

Expected: FAIL because `two_round_trajectory.py` does not exist yet.

- [ ] **Step 3: Add the minimal two-round record and feedback helpers**

```python
@dataclass(frozen=True)
class RoundStepRecord:
    step_index: int
    action_type: str
    prompt_variant: str
    prompt_params: dict[str, object]
    sam_mask_path: str
    iou: float
    dice: float
    mask_area_ratio: float
```

```python
@dataclass(frozen=True)
class FeedbackRecord:
    feedback_type: str
    missing_area_ratio: float
    extra_area_ratio: float
    missing_component_count: int
    extra_component_count: int
```

```python
def classify_feedback(*, missing_area_ratio: float, extra_area_ratio: float, epsilon: float = 0.02) -> FeedbackRecord:
    if missing_area_ratio <= epsilon and extra_area_ratio <= epsilon:
        return FeedbackRecord("already_good", missing_area_ratio, extra_area_ratio, 0, 0)
    if missing_area_ratio > epsilon and extra_area_ratio <= epsilon:
        return FeedbackRecord("under_segmented", missing_area_ratio, extra_area_ratio, 0, 0)
    if extra_area_ratio > epsilon and missing_area_ratio <= epsilon:
        return FeedbackRecord("over_segmented", missing_area_ratio, extra_area_ratio, 0, 0)
    return FeedbackRecord("mixed_error", missing_area_ratio, extra_area_ratio, 0, 0)
```

- [ ] **Step 4: Re-run the trajectory tests and verify they pass**

Run: `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_two_round_trajectory.py -q`

Expected: PASS.

### Task 3: Add negative-point capable prompts and round-2 correction generation

**Files:**
- Modify: `instruction_focus_sam/prompt_skills.py`
- Modify: `instruction_focus_sam/model_adapters.py`
- Modify: `instruction_focus_sam/sam_executor.py`
- Modify: `instruction_focus_sam/two_round_trajectory.py`
- Create: `tests/test_two_round_prompt_corrections.py`

- [ ] **Step 1: Write the failing tests for negative points and correction prompt generation**

```python
from instruction_focus_sam.prompt_skills import Prompt
from instruction_focus_sam.two_round_trajectory import build_round2_correction_specs


def test_prompt_can_store_negative_points() -> None:
    prompt = Prompt(kind="point", point=(10.0, 10.0), negative_points=((20.0, 20.0),))
    assert prompt.negative_points == ((20.0, 20.0),)
```

```python
def test_build_round2_correction_specs_emits_negative_point_for_extra_region() -> None:
    specs = build_round2_correction_specs(
        feedback_type="over_segmented",
        missing_mask=[[False]],
        extra_mask=[[True]],
        image_shape=(32, 32),
    )
    assert any(spec.action_type == "add_neg_point" for spec in specs)
```

- [ ] **Step 2: Run the correction tests and verify they fail**

Run: `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_two_round_prompt_corrections.py -q`

Expected: FAIL because negative prompts and correction generators are missing.

- [ ] **Step 3: Extend prompt representation and SAM adapter for positive/negative labels**

```python
@dataclass(frozen=True)
class Prompt:
    kind: str
    point: Point | None = None
    points: tuple[Point, ...] | None = None
    negative_points: tuple[Point, ...] | None = None
    box: Box | None = None
```

```python
points = list(prompt.points or ())
labels = [1] * len(points)
if prompt.point is not None:
    points.append(prompt.point)
    labels.append(1)
for point in prompt.negative_points or ():
    points.append(point)
    labels.append(0)
```

- [ ] **Step 4: Implement bounded round-2 correction spec generation**

```python
def build_round2_correction_specs(...) -> list[CorrectionPromptSpec]:
    # under_segmented -> add_pos_point / add_local_box
    # over_segmented -> add_neg_point / tighten_box
    # mixed_error -> pos_neg_points / pos_point_tight_box
```

- [ ] **Step 5: Re-run the correction tests and verify they pass**

Run: `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_two_round_prompt_corrections.py -q`

Expected: PASS.

### Task 4: Add two-round metrics, mask-diff feedback extraction, and trajectory writer

**Files:**
- Modify: `instruction_focus_sam/two_round_trajectory.py`
- Create: `tests/test_two_round_writer.py`

- [ ] **Step 1: Write the failing tests for mask-diff feedback extraction and writer output**

```python
from pathlib import Path

import numpy as np

from instruction_focus_sam.two_round_trajectory import (
    build_feedback_from_masks,
    TwoRoundTrajectoryWriter,
)


def test_build_feedback_from_masks_detects_missing_and_extra_regions() -> None:
    gt = np.zeros((8, 8), dtype=bool)
    pred = np.zeros((8, 8), dtype=bool)
    gt[2:6, 2:6] = True
    pred[3:7, 3:7] = True
    feedback = build_feedback_from_masks(predicted_mask=pred, gt_mask=gt)
    assert feedback.feedback_type == "mixed_error"
```

```python
def test_two_round_writer_persists_round1_round2_and_summary(tmp_path: Path) -> None:
    writer = TwoRoundTrajectoryWriter(tmp_path)
    writer.write_manifest({"dataset_name": "mixed_two_round"})
    writer.write_trajectory(...)
    assert (tmp_path / "trajectories.jsonl").exists()
    assert (tmp_path / "summary.csv").exists()
```

- [ ] **Step 2: Run the writer tests and verify they fail**

Run: `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_two_round_writer.py -q`

Expected: FAIL because feedback extraction and writer are not implemented.

- [ ] **Step 3: Implement feedback extraction and trajectory serialization**

```python
def build_feedback_from_masks(*, predicted_mask: np.ndarray, gt_mask: np.ndarray) -> FeedbackRecord:
    missing_mask = np.logical_and(gt_mask, np.logical_not(predicted_mask))
    extra_mask = np.logical_and(predicted_mask, np.logical_not(gt_mask))
    ...
```

```python
class TwoRoundTrajectoryWriter:
    def write_trajectory(...):
        # save focus map, round1 mask, round2 mask, preview, jsonl row
```

- [ ] **Step 4: Re-run the writer tests and verify they pass**

Run: `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_two_round_writer.py -q`

Expected: PASS.

### Task 5: Add a dedicated two-round mixed build script

**Files:**
- Create: `experiments/build_two_round_mixed_trajectory_dataset.py`
- Modify: `instruction_focus_sam/two_round_trajectory.py`
- Create: `tests/test_build_two_round_mixed_dataset.py`

- [ ] **Step 1: Write the failing smoke test for a tiny mixed dataset build**

```python
from pathlib import Path

from experiments.build_two_round_mixed_trajectory_dataset import build_two_round_dataset_from_samples


def test_build_two_round_dataset_from_samples_writes_trajectory_rows(tmp_path: Path) -> None:
    # Build one synthetic sample and assert trajectories.jsonl + summary.csv are written.
```

- [ ] **Step 2: Run the mixed builder tests and verify they fail**

Run: `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_build_two_round_mixed_dataset.py -q`

Expected: FAIL because the dedicated builder does not exist yet.

- [ ] **Step 3: Implement the new two-round builder without breaking the single-round script**

```python
def build_two_round_dataset_from_samples(
    *,
    samples: list[SegmentationSample],
    out_dir: Path,
    text_encoder,
    dense_extractor,
    sam_executor,
    ...
) -> None:
    # round1 specs -> round1 mask -> feedback -> round2 specs -> round2 mask -> write trajectory
```

```python
parser.add_argument("--dataset-type", choices=("kvasir", "isic_raw", "voc"))
parser.add_argument("--mode", choices=("medical_only", "voc_only", "mixed"), default="mixed")
```

- [ ] **Step 4: Re-run the mixed builder tests and verify they pass**

Run: `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_build_two_round_mixed_dataset.py -q`

Expected: PASS.

### Task 6: Add preview rendering for two-round trajectories

**Files:**
- Modify: `instruction_focus_sam/two_round_trajectory.py`
- Create: `tests/test_two_round_preview.py`

- [ ] **Step 1: Write the failing test for two-round preview generation**

```python
from pathlib import Path

import numpy as np

from instruction_focus_sam.two_round_trajectory import save_two_round_preview


def test_save_two_round_preview_writes_png(tmp_path: Path) -> None:
    save_two_round_preview(
        image=np.zeros((32, 32, 3), dtype=np.uint8),
        focus_map=np.ones((8, 8), dtype=np.float32),
        round1_mask=np.zeros((32, 32), dtype=bool),
        round2_mask=np.zeros((32, 32), dtype=bool),
        gt_mask=np.zeros((32, 32), dtype=bool),
        out_path=tmp_path / "preview.png",
    )
    assert (tmp_path / "preview.png").exists()
```

- [ ] **Step 2: Run the preview test and verify it fails**

Run: `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_two_round_preview.py -q`

Expected: FAIL because the preview helper is missing.

- [ ] **Step 3: Implement a PIL-based round1/round2/GT preview renderer**

```python
def save_two_round_preview(...):
    # panel 1: original + round1 prompt
    # panel 2: round1 mask overlay
    # panel 3: round2 prompt
    # panel 4: round2 mask overlay
    # panel 5: GT overlay
```

- [ ] **Step 4: Re-run the preview test and verify it passes**

Run: `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_two_round_preview.py -q`

Expected: PASS.

### Task 7: Run targeted verification and a real small mixed smoke build

**Files:**
- Verify only

- [ ] **Step 1: Run the focused test suite**

Run: `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_real_samples_mixed.py tests/test_two_round_trajectory.py tests/test_two_round_prompt_corrections.py tests/test_two_round_writer.py tests/test_build_two_round_mixed_dataset.py tests/test_two_round_preview.py -q`

Expected: PASS.

- [ ] **Step 2: Verify the CLI entrypoint**

Run: `C:\Users\10084\anaconda3\python.exe experiments\build_two_round_mixed_trajectory_dataset.py --help`

Expected: Usage output with `kvasir`, `isic_raw`, and `voc` dataset choices.

- [ ] **Step 3: Run a tiny real-data smoke build**

Run: `C:\Users\10084\anaconda3\envs\pytorch\python.exe experiments\build_two_round_mixed_trajectory_dataset.py --dataset-type kvasir --dataset-root C:\Users\10084\Desktop\skill-sam-agent\data\kvasir_seg_raw\Kvasir-SEG --max-samples 2 --device cuda --visualize-count 1 --out-dir outputs\two_round_kvasir_smoke`

Expected: `manifest.json`, `trajectories.jsonl`, `summary.csv`, `masks/`, and `previews/` are written.

- [ ] **Step 4: Summarize output fields, sample counts, and any residual risks**

Expected summary:
- Number of trajectories written
- Number of improved vs unchanged vs degraded outcomes
- Any dataset-specific blockers left for ISIC or VOC

## Self-Review

- Spec coverage: mixed sample discovery, two-round records, feedback extraction, correction prompts, trajectory serialization, new builder, and preview rendering are all covered.
- Placeholder scan: no `TODO`, `TBD`, or deferred wording remains.
- Type consistency: the new implementation is isolated into `two_round_trajectory.py` and `build_two_round_mixed_trajectory_dataset.py`, preserving the current single-round path.
