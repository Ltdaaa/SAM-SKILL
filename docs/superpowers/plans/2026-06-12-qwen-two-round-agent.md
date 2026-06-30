# Qwen Two-Round Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a local Qwen LoRA policy from the two-round trajectory dataset and reconnect it to a no-GT two-round evaluation loop.

**Architecture:** Build two pure helper layers first: one for trajectory label aggregation and SFT prompt export, one for inference-safe round-2 state features and correction prompt synthesis. Then add a lightweight LoRA trainer and a dedicated two-round Qwen evaluator.

**Tech Stack:** Python, NumPy, transformers, peft, torch, SAM, CLIP, DINOv3

---

### Task 1: Lock aggregation and round-2 state behavior with tests

**Files:**
- Create: `tests/test_qwen_trajectory_sft.py`
- Create: `tests/test_two_round_agent_features.py`

- [ ] Write failing tests for round-1 aggregation, round-2 best-label mapping, and inference-safe round-2 prompt synthesis.
- [ ] Run:
  `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_qwen_trajectory_sft.py tests/test_two_round_agent_features.py -q`
- [ ] Verify failure is caused by missing modules/functions.

### Task 2: Implement shared prompting and SFT aggregation

**Files:**
- Create: `instruction_focus_sam/qwen_prompting.py`
- Create: `instruction_focus_sam/qwen_trajectory_sft.py`
- Modify: `instruction_focus_sam/qwen_manager.py`

- [ ] Add generic Qwen action prompt building and action parsing with configurable candidate actions.
- [ ] Add canonical round-1 aggregation and round-2 best-label aggregation.
- [ ] Re-run:
  `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_qwen_trajectory_sft.py -q`

### Task 3: Implement inference-safe round-2 features and correction prompts

**Files:**
- Create: `instruction_focus_sam/two_round_agent_features.py`

- [ ] Add focus-mask state features.
- [ ] Add round-2 correction prompt synthesis from `focus_map + round1_mask + round1_prompt`.
- [ ] Re-run:
  `C:\Users\10084\anaconda3\python.exe -m pytest tests/test_two_round_agent_features.py -q`

### Task 4: Add export, training, and runtime agent entrypoints

**Files:**
- Create: `experiments/export_qwen_two_round_sft_dataset.py`
- Create: `experiments/train_qwen_two_round_lora.py`
- Create: `instruction_focus_sam/two_round_qwen_agent.py`
- Create: `experiments/run_qwen_two_round_evaluation.py`

- [ ] Export grouped SFT JSONL.
- [ ] Add minimal local LoRA training flow.
- [ ] Add two-round Qwen agent and evaluation script.

### Task 5: Verify end to end

**Files:**
- Modify as needed from prior tasks only

- [ ] Run targeted unit tests.
- [ ] Run export `--help` and a tiny export smoke.
- [ ] Run a tiny LoRA smoke training.
- [ ] Run a tiny two-round evaluation smoke.
- [ ] Summarize artifacts and next full-run command.
