# Qwen Zero-Shot Manager Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the current lightweight scheduler with a zero-shot local `Qwen2.5-3B-Instruct` manager, run full evaluation on Kvasir, ISIC, and VOC, and leave a clean path for later trajectory-supervised training.

**Architecture:** Keep the CLIP/DINO/focus/SAM stack unchanged and swap only the decision layer. Add a `QwenManager` that converts structured focus/DINO statistics plus the text instruction into a constrained JSON action choice, with strict parsing and a rule-based fallback to keep full-batch runs stable.

**Tech Stack:** Python, NumPy, dataclasses, `transformers`, existing `instruction_focus_sam` modules, pytest.

---

### Task 1: Add Qwen manager tests and minimal local inference wrapper

**Files:**
- Create: `tests/test_qwen_manager.py`
- Create: `instruction_focus_sam/qwen_manager.py`
- Modify: `instruction_focus_sam/__init__.py`

- [ ] **Step 1: Write failing tests for prompt formatting, JSON parsing, and fallback behavior**
- [ ] **Step 2: Run `pytest tests/test_qwen_manager.py -q` and verify the tests fail for the expected missing-module behavior**
- [ ] **Step 3: Implement the minimal `QwenManager`, prompt formatter, response parser, and local backend protocol**
- [ ] **Step 4: Re-run `pytest tests/test_qwen_manager.py -q` and verify it passes**

### Task 2: Thread text instruction through the pipeline without breaking existing managers

**Files:**
- Modify: `instruction_focus_sam/pipeline.py`
- Modify: `tests/test_manager_and_pipeline.py`

- [ ] **Step 1: Write a failing pipeline test showing the manager can receive text instruction context**
- [ ] **Step 2: Run `pytest tests/test_manager_and_pipeline.py -q` and verify the new test fails**
- [ ] **Step 3: Extend the manager protocol and pipeline call path so text-aware managers can consume instruction context while existing managers still work unchanged**
- [ ] **Step 4: Re-run `pytest tests/test_manager_and_pipeline.py -q` and verify it passes**

### Task 3: Add a reusable full-dataset evaluation script for Qwen zero-shot scheduling

**Files:**
- Create: `experiments/run_qwen_full_evaluation.py`
- Modify: `instruction_focus_sam/real_samples.py`
- Modify: `instruction_focus_sam/batch_summary.py`
- Create: `tests/test_qwen_full_evaluation.py`

- [ ] **Step 1: Write failing tests for mixed dataset loading, per-dataset summary writing, and overall summary aggregation**
- [ ] **Step 2: Run `pytest tests/test_qwen_full_evaluation.py -q` and verify the tests fail**
- [ ] **Step 3: Implement the evaluation script with dataset loops for Kvasir, ISIC, and VOC, using the new `QwenManager` and existing oracle/summary utilities**
- [ ] **Step 4: Re-run `pytest tests/test_qwen_full_evaluation.py -q` and verify it passes**

### Task 4: Register model/config entry points and Qwen-ready CLI plumbing

**Files:**
- Modify: `configs/local_models.example.json`
- Modify: `configs/local_models.json` if a real local Qwen path is confirmed
- Modify: `instruction_focus_sam/local_models.py` only if helper accessors are needed

- [ ] **Step 1: Add a config-facing test or smoke assertion if needed for the new local model name**
- [ ] **Step 2: Add the `qwen2_5_3b_instruct` asset convention and keep it optional so tests do not depend on a real checkpoint**
- [ ] **Step 3: Verify existing registry behavior still works for current CLIP/DINO/SAM assets**

### Task 5: Run targeted verification and then attempt real zero-shot evaluation

**Files:**
- Verify only

- [ ] **Step 1: Run the focused suite**
  `pytest tests/test_qwen_manager.py tests/test_manager_and_pipeline.py tests/test_qwen_full_evaluation.py -q`
- [ ] **Step 2: Run a CLI smoke check**
  `python experiments/run_qwen_full_evaluation.py --help`
- [ ] **Step 3: Search for a real local `Qwen2.5-3B-Instruct` checkpoint and wire it into config if found**
- [ ] **Step 4: If the checkpoint exists and runtime dependencies are present, run the real full evaluation on Kvasir, ISIC, and VOC and capture `rows.jsonl`, per-dataset `summary.json`, and `all_datasets_summary.json`**
- [ ] **Step 5: Report the actual verified status, including any blocker such as missing weights or missing `torch/transformers` runtime**

## Self-Review

- Spec coverage: zero-shot Qwen manager, pipeline integration, three-dataset evaluation, and later training handoff are all represented.
- Placeholder scan: no `TODO` or deferred implementation markers remain.
- Type consistency: the plan keeps the existing manager interface shape and adds text-aware context in a backward-compatible way.
