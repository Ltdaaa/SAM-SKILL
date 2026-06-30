# Centroid Manager Calibration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a lightweight trainable centroid-based manager artifact and evaluate it against the current rule-based manager under the improved projector.

**Architecture:** Reuse the current focus-feature extraction and oracle-action computation to fit a `CentroidManager` on real Kvasir samples, serialize the learned centroids, and allow the batch probe script to load that artifact for inference. The front-end projector, prompt skills, and SAM path remain unchanged.

**Tech Stack:** Python, NumPy, JSON, pytest, PyTorch-backed real inference scripts

---

### Task 1: Add red tests for centroid-manager serialization

**Files:**
- Modify: `tests/test_manager_and_pipeline.py`
- Test: `tests/test_manager_and_pipeline.py`

- [ ] **Step 1: Write failing tests**

```python
def test_centroid_manager_round_trips_through_payload(tmp_path: Path) -> None:
    rows = [
        {"mean_value": 0.1, "component_count": 1.0},
        {"mean_value": 0.8, "component_count": 4.0},
    ]
    labels = ["point", "box"]
    manager = CentroidManager(("mean_value", "component_count")).fit(rows, labels)
    path = tmp_path / "manager.json"

    save_centroid_manager_json(path, manager)
    loaded = load_centroid_manager_json(path)

    assert loaded.select({"mean_value": 0.09, "component_count": 1.0}) == "point"
    assert loaded.select({"mean_value": 0.79, "component_count": 4.0}) == "box"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_manager_and_pipeline.py -q`
Expected: FAIL because the centroid manager JSON helpers do not exist yet.

### Task 2: Implement centroid-manager artifact support

**Files:**
- Modify: `instruction_focus_sam/manager.py`
- Test: `tests/test_manager_and_pipeline.py`

- [ ] **Step 1: Add minimal serialization helpers**

Implement:

- `DEFAULT_MANAGER_FEATURE_NAMES`
- `CentroidManager.to_payload()`
- `CentroidManager.from_payload(...)`
- `save_centroid_manager_json(path, manager)`
- `load_centroid_manager_json(path)`

- [ ] **Step 2: Run tests to verify they pass**

Run: `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_manager_and_pipeline.py -q`
Expected: PASS

### Task 3: Add centroid-manager training script

**Files:**
- Create: `experiments/train_centroid_manager.py`
- Modify: `instruction_focus_sam/manager.py` if a small helper is still needed

- [ ] **Step 1: Implement script**

The script must:

- load the existing projector artifact
- build focus maps on real Kvasir samples
- compute `focus_statistics(...)`
- derive `oracle_action` with `evaluate_prompt_actions(...)`
- exclude the current 5-sample observation range from manager fitting
- fit `CentroidManager(DEFAULT_MANAGER_FEATURE_NAMES)`
- save a manager JSON artifact and summary JSON

- [ ] **Step 2: Verify script compiles**

Run: `C:\Users\10084\anaconda3\envs\pytorch\python.exe -m compileall instruction_focus_sam experiments`
Expected: PASS

### Task 4: Load trained manager in the batch probe

**Files:**
- Modify: `experiments/run_kvasir_batch_probe.py`

- [ ] **Step 1: Add optional manager artifact loading**

Add an argument such as:

```python
parser.add_argument("--manager-artifact", type=Path, default=None)
```

Behavior:

- if omitted, keep `RuleBasedManager()`
- if provided, load `CentroidManager` from JSON and inject it into `InstructionFocusSamPipeline`

- [ ] **Step 2: Re-run targeted tests**

Run: `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_manager_and_pipeline.py -q`
Expected: PASS

### Task 5: Train and compare managers on real data

**Files:**
- Modify: `outputs/...` artifacts only

- [ ] **Step 1: Train centroid manager**

Run:

```powershell
C:\Users\10084\anaconda3\envs\pytorch\python.exe experiments\train_centroid_manager.py `
  --max-samples 1000 `
  --exclude-start-index 20 `
  --exclude-count 5 `
  --projector-path outputs\kvasir_alignment_training\train1000_v2_sparse_area_minmax\clip_to_dino_projector.npz `
  --out-dir outputs\kvasir_manager_training\centroid_train995
```

- [ ] **Step 2: Evaluate the trained manager**

Run:

```powershell
C:\Users\10084\anaconda3\envs\pytorch\python.exe experiments\run_kvasir_batch_probe.py `
  --max-samples 5 `
  --start-index 20 `
  --visualize-count 3 `
  --projector-path outputs\kvasir_alignment_training\train1000_v2_sparse_area_minmax\clip_to_dino_projector.npz `
  --manager-artifact outputs\kvasir_manager_training\centroid_train995\centroid_manager.json `
  --out-dir outputs\kvasir_batch_probe\holdout5_centroid_manager_train995
```

- [ ] **Step 3: Compare summaries**

Compare:

- baseline rule manager
- full-projector + rule manager
- full-projector + centroid manager

using `mean_manager_iou`, `mean_oracle_iou`, `manager_oracle_match_rate`, and `mean_mask_area_ratio`.
