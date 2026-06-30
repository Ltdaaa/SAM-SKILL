# Qwen Two-Round Agent Design

## Goal

Use the existing two-round trajectory dataset to train a local `Qwen2.5-3B-Instruct` LoRA policy that can make:

1. a round-1 prompt action decision: `point / box / point_box`
2. a round-2 correction decision from inference-available state only

The final system must avoid `GT` leakage during inference and must remain lightweight enough to run on the current laptop setup.

## Key Constraints

- Training labels may use trajectory outcomes and `GT`.
- Inference inputs must not use `GT`, oracle IoU, or error masks derived from `GT`.
- The current two-round dataset contains label conflicts:
  - one image has multiple round-1 explored actions
  - one round-1 state can branch to multiple round-2 corrections
- The current laptop has limited VRAM, so the training stack must avoid unnecessary dependencies.

## Decisions

### 1. Two-stage policy

- Stage 1:
  choose one action from `point / box / point_box`
- Stage 2:
  choose one correction family from `keep / add_pos_point / add_neg_point / refine_box`

This keeps round-2 inference feasible while still using the richer two-round trajectories.

### 2. Label aggregation

- Round-1 labels are built per image using only canonical round-1 variants:
  - `point_center`
  - `box_tight`
  - `point_box_center_tight`
- For each image, the best final `round2_iou` among the canonical branch of each action defines the round-1 target label.
- Round-2 labels are built per round-1 state:
  `(dataset_name, image_id, round1_prompt_variant)`
- If a state has multiple correction branches, keep only the correction family with the highest final `round2_iou`.

### 3. No-GT round-2 state

Round-2 inputs are built from:

- text instruction
- focus statistics
- round-1 action history
- round-1 mask geometry
- focus-vs-mask consistency features

No `GT` feedback fields are exposed to the model at inference time.

### 4. Lightweight training stack

- Export grouped SFT JSONL with `system/user/assistant` style rows.
- Train local `Qwen2.5-3B-Instruct` with `transformers + peft`.
- Avoid `trl`, `datasets`, and `bitsandbytes` as hard requirements.
- Use small batch, gradient accumulation, and checkpointing.

## Files

- `instruction_focus_sam/qwen_prompting.py`
- `instruction_focus_sam/qwen_trajectory_sft.py`
- `instruction_focus_sam/two_round_agent_features.py`
- `instruction_focus_sam/two_round_qwen_agent.py`
- `experiments/export_qwen_two_round_sft_dataset.py`
- `experiments/train_qwen_two_round_lora.py`
- `experiments/run_qwen_two_round_evaluation.py`

## Validation

- Unit tests for label aggregation and round-2 state feature logic
- SFT export smoke test
- LoRA training smoke run on a tiny subset
- Two-round evaluation smoke run
