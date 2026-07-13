# Qwen semantic alignment path

This note documents how target semantics are injected into the current Qwen candidate-ranker experiment.

## Data-side instruction field

experiments/add_target_instructions.py adds an instruction field to each trajectory row:

- Kvasir: segment the polyp
- ISIC: segment the skin lesion
- VOC: segment the {class}

The older 	ext_instruction field may still contain legacy labels, but the Qwen script gives priority to instruction.

## State attachment

experiments/train_eval_qwen_candidate_ranker.py calls ttach_instructions(states, data_dirs) after loading trajectory states. It builds a (domain, image_id, round1_variant) -> instruction mapping from 	rajectories.jsonl, then attaches the target text onto each state.

## Prompt construction

uild_user_prompt(state, candidate) writes the target text into the user prompt as:

Segmentation instruction: {instruction}

The same prompt also includes domain, image id, round-1 prompt variant, current mask features, and the concrete candidate action.

## Multimodal input

QwenStateCollator renders the visual candidate board and combines it with the text prompt through Qwen's chat template:

1. Image content: original image / focus map / current mask contour / candidate overlay.
2. Text content: system prompt plus user prompt containing the segmentation instruction.
3. processor(text=texts, images=images, ...) tokenizes text and image together.

The value head then predicts the candidate's expected Delta IoU from Qwen's final hidden representation.

## Current audit conclusion

The instruction is present in both training and inference. A counterfactual prompt test showed changing the instruction changes Qwen scores, but often does not flip the selected action. The likely reason is that current instructions are mostly domain/category-level, while the visual candidate board and focus map already provide strong cues. Therefore, the model can partially solve the task without relying heavily on text semantics.

For a stronger semantic-alignment test, run an ablation with:

- correct instruction
- generic instruction
- shuffled/wrong instruction

and compare action flip rate, offline Delta IoU, and final SAM IoU.
