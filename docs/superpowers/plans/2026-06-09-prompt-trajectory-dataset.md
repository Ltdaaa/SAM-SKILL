# Prompt Trajectory Dataset Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a single-round prompt trajectory dataset generator that enumerates standard `point`, `box`, and `point_box` prompt variants, runs SAM once per variant, and writes structured case/trial/outcome records plus masks and previews.

**Architecture:** Reuse the existing CLIP/DINO/focus/SAM path to produce one `focus_map` per `(image, text)` case, then add a new trajectory layer that expands that case into many prompt trials. Each trial stores prompt metadata, SAM mask, and metrics; each case stores the final outcome summary across all trials.

**Tech Stack:** Python, NumPy, dataclasses, JSONL/CSV serialization, existing `instruction_focus_sam` modules, pytest.

---

### Task 1: Define prompt trajectory data structures

**Files:**
- Create: `instruction_focus_sam/trajectory_dataset.py`
- Test: `tests/test_trajectory_dataset.py`

- [ ] **Step 1: Write the failing tests for serialization-safe case/trial records**
- [ ] **Step 2: Run `pytest tests/test_trajectory_dataset.py -q` and verify failure**
- [ ] **Step 3: Add minimal dataclasses and helpers for case/trial/final-outcome payloads**
- [ ] **Step 4: Re-run `pytest tests/test_trajectory_dataset.py -q` and verify pass**

### Task 2: Add standard prompt variant generation

**Files:**
- Modify: `instruction_focus_sam/prompt_skills.py`
- Modify: `instruction_focus_sam/trajectory_dataset.py`
- Test: `tests/test_trajectory_dataset.py`

- [ ] **Step 1: Write failing tests for standard point/box/point_box variants**
- [ ] **Step 2: Run `pytest tests/test_trajectory_dataset.py -q` and verify failure**
- [ ] **Step 3: Implement GT-driven prompt variant builders with quality tags**
- [ ] **Step 4: Re-run `pytest tests/test_trajectory_dataset.py -q` and verify pass**

### Task 3: Add trial evaluation and case-level outcome aggregation

**Files:**
- Modify: `instruction_focus_sam/action_evaluation.py`
- Modify: `instruction_focus_sam/trajectory_dataset.py`
- Test: `tests/test_trajectory_dataset.py`

- [ ] **Step 1: Write failing tests for per-trial metric capture and best/worst outcome aggregation**
- [ ] **Step 2: Run `pytest tests/test_trajectory_dataset.py -q` and verify failure**
- [ ] **Step 3: Implement batch trial evaluation, metric bucketing, and final outcome summary**
- [ ] **Step 4: Re-run `pytest tests/test_trajectory_dataset.py -q` and verify pass**

### Task 4: Add dataset writer and preview integration

**Files:**
- Modify: `instruction_focus_sam/visualization.py`
- Modify: `instruction_focus_sam/trajectory_dataset.py`
- Test: `tests/test_trajectory_dataset.py`

- [ ] **Step 1: Write failing tests for JSONL/CSV manifest writing and relative artifact paths**
- [ ] **Step 2: Run `pytest tests/test_trajectory_dataset.py -q` and verify failure**
- [ ] **Step 3: Implement output layout creation, mask saving, focus-map saving, and preview saving**
- [ ] **Step 4: Re-run `pytest tests/test_trajectory_dataset.py -q` and verify pass**

### Task 5: Add end-to-end build script

**Files:**
- Create: `experiments/build_prompt_trajectory_dataset.py`
- Modify: `instruction_focus_sam/real_samples.py`
- Test: `tests/test_build_prompt_trajectory_dataset.py`

- [ ] **Step 1: Write the failing smoke test for building a tiny dataset from synthetic or fixture samples**
- [ ] **Step 2: Run `pytest tests/test_build_prompt_trajectory_dataset.py -q` and verify failure**
- [ ] **Step 3: Implement the CLI script that loads samples, generates text templates, builds focus maps, enumerates prompt trials, and writes outputs**
- [ ] **Step 4: Re-run `pytest tests/test_build_prompt_trajectory_dataset.py -q` and verify pass**

### Task 6: Run targeted verification and smoke build

**Files:**
- Verify only

- [ ] **Step 1: Run `pytest tests/test_trajectory_dataset.py tests/test_build_prompt_trajectory_dataset.py -q`**
- [ ] **Step 2: Run `python experiments/build_prompt_trajectory_dataset.py --help`**
- [ ] **Step 3: Run a tiny local smoke build on a very small Kvasir subset and inspect generated `manifest.json`, `cases.jsonl`, and `trials.jsonl`**
- [ ] **Step 4: Summarize output paths, sample counts, and any residual risks**

## Self-Review

- Spec coverage: prompt variants, trial records, case outcome summaries, output layout, and batch generator are all covered.
- Placeholder scan: no `TODO`, `TBD`, or deferred implementation language remains.
- Type consistency: the plan assumes `case`, `trial`, and `final_outcome` live in `trajectory_dataset.py`, with prompt generation split between `prompt_skills.py` and `trajectory_dataset.py`.
