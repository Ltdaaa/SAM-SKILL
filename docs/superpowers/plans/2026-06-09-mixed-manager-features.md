# Mixed Manager Features Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a mixed manager-feature extractor that combines focus statistics with compact DINO pooled features, then retrain and re-evaluate the centroid manager.

**Architecture:** Introduce a dedicated manager-feature module, extend the pipeline to optionally consume dense features for manager routing, and switch centroid-manager training/inference to the mixed feature representation while leaving the rule-manager path unchanged.

**Tech Stack:** Python, NumPy, pytest, PyTorch-backed real inference scripts

---

### Task 1: Add red tests for mixed feature extraction

**Files:**
- Create: `tests/test_manager_features.py`
- Modify: `tests/test_manager_and_pipeline.py`

- [ ] **Step 1: Write failing tests**

```python
def test_build_mixed_manager_features_includes_stats_and_pooled_features() -> None:
    dense = np.zeros((2, 2, 4), dtype=np.float32)
    dense[0, 0] = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    dense[1, 1] = np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    focus_map = np.asarray([[1.0, 0.1], [0.2, 0.3]], dtype=np.float32)

    features = build_mixed_manager_features(dense, focus_map, pooled_dim=2, topk_ratio=0.25)

    assert "mean_value" in features
    assert "dino_local_mean_0" in features
    assert "dino_local_max_1" in features
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_manager_features.py tests/test_manager_and_pipeline.py -q`
Expected: FAIL because the mixed feature module and pipeline support do not exist yet.

### Task 2: Implement mixed feature extraction and pipeline support

**Files:**
- Create: `instruction_focus_sam/manager_features.py`
- Modify: `instruction_focus_sam/pipeline.py`
- Modify: `instruction_focus_sam/manager.py`

- [ ] **Step 1: Implement the feature extractor**

Implement:

- `build_mixed_manager_features(dense_features, focus_map, threshold=0.5, topk_ratio=0.1, pooled_dim=16)`
- `default_mixed_manager_feature_names(...)`
- deterministic block-compression helpers for pooled DINO vectors

- [ ] **Step 2: Extend the pipeline**

Allow:

- default rule-manager path to keep using `focus_statistics(...)`
- centroid-manager path to pass `dense_features` into a custom feature extractor

- [ ] **Step 3: Run tests to verify they pass**

Run: `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_manager_features.py tests/test_manager_and_pipeline.py -q`
Expected: PASS

### Task 3: Switch centroid training and inference to mixed features

**Files:**
- Modify: `experiments/train_centroid_manager.py`
- Modify: `experiments/run_kvasir_batch_probe.py`

- [ ] **Step 1: Use mixed features in manager training**

Training rows should store:

- `focus_features` for human-readable statistics
- `manager_features` for the actual mixed feature vector used to fit the centroid manager

- [ ] **Step 2: Use mixed features only when a centroid artifact is loaded**

Rule-manager path stays unchanged.

- [ ] **Step 3: Verify script compilation**

Run: `C:\Users\10084\anaconda3\envs\pytorch\python.exe -m compileall instruction_focus_sam experiments`
Expected: PASS

### Task 4: Retrain and evaluate the mixed-feature centroid manager

**Files:**
- Modify: `outputs/...` artifacts only

- [ ] **Step 1: Rebuild the centroid-manager chunks with mixed features**

Re-run the chunked centroid-manager training flow using the full-projector artifact.

- [ ] **Step 2: Merge the chunks into one final centroid artifact**

Save the merged artifact under a new output directory.

- [ ] **Step 3: Evaluate on the current observation split**

Run the batch probe with:

- `train1000_v2_sparse_area_minmax` projector
- the new mixed-feature centroid artifact

- [ ] **Step 4: Compare against previous manager variants**

Compare:

- baseline rule manager
- full-projector + rule manager
- full-projector + statistics-only centroid manager
- full-projector + mixed-feature centroid manager
