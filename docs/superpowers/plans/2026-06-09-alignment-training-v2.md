# Alignment Training V2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the closed-form foreground-background alignment fit with a differentiable target-vector optimization that adds sparse and area constraints while preserving the existing projector and evaluation pipeline.

**Architecture:** Keep CLIP, DINOv3, focus-map generation, manager, and SAM inference unchanged. Introduce a small training loop in `alignment_training.py` that learns one normalized DINO-space target vector from frozen dense features and soft mask targets, then converts that vector back into the existing `LinearTextProjector` artifact.

**Tech Stack:** Python, NumPy, PyTorch, pytest

---

### Task 1: Add red tests for differentiable alignment helpers

**Files:**
- Modify: `tests/test_alignment_training.py`
- Test: `tests/test_alignment_training.py`

- [ ] Add tests for soft area ratio computation, sparse/area loss reporting, and learned vector alignment behavior.
- [ ] Run: `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_alignment_training.py -q`
- [ ] Confirm at least one new test fails because the training helpers do not exist yet.

### Task 2: Implement differentiable alignment training

**Files:**
- Modify: `instruction_focus_sam/alignment_training.py`
- Modify: `experiments/train_kvasir_alignment.py`
- Test: `tests/test_alignment_training.py`

- [ ] Add torch-backed helpers to compute normalized response logits, alignment loss, sparse loss, soft area loss, and the optimization loop for a target vector.
- [ ] Keep the existing projector serialization API unchanged so evaluation scripts can continue loading `.npz` files.
- [ ] Extend the training script with small, explicit hyperparameters such as epochs, learning rate, `lambda_sparse`, `lambda_area`, and threshold temperature.

### Task 3: Verify locally and run a minimal real experiment

**Files:**
- Modify: `outputs/...` artifacts only

- [ ] Run: `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_alignment_training.py -q`
- [ ] Run: `C:\Users\10084\anaconda3\envs\pytorch\python.exe -m compileall instruction_focus_sam experiments`
- [ ] Train on the existing 20-sample split with the new losses.
- [ ] Re-run the unchanged 5-sample holdout evaluation with and without the trained projector.

### Task 4: Compare metrics and inspect regressions

**Files:**
- Modify: `outputs/...` artifacts only

- [ ] Compare `mean_manager_iou`, `mean_oracle_iou`, and `mean_mask_area_ratio` against the recorded baseline holdout.
- [ ] Check at least two visualization figures to confirm whether focus and box prompts become less over-extended.
- [ ] Report remaining failure modes clearly if the first hyperparameter setting does not beat baseline.
