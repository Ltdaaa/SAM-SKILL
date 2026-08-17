# SkillSAM paper code map

This document maps the scripts synced for the paper experiments to their
roles. Dataset files, model checkpoints, cached embeddings, and generated
outputs are intentionally not committed.

## Reported fold tables and ablations

- `experiments/benchmark_fold_table.py` aggregates the PASCAL-5i and
  COCO-20i four-fold results used by the paper tables.
- `experiments/ablation_fold_table.py` produces the progressive RCP,
  candidate-correction, and value-routing ablation table.
- `experiments/eval_voc_full_clean_relocalize_r2_rcp.py` evaluates the
  recall-enhanced VOC Round-1 and clean relocalization Round-2 candidates.
- `experiments/eval_coco_jsonl_clean_relocalize_r2_rcp.py` provides the
  corresponding COCO evaluation path.

The two table-generation scripts above use a
`HistGradientBoostingRegressor` for the reported offline candidate-ranking
numbers. This is the exact implementation used to obtain those tables.

## Qwen2.5-VL value-routing experiments

- `experiments/train_qwen_delta_value_head.py` trains the Qwen2.5-VL
  candidate value head.
- `experiments/train_qwen_pairwise_r2_lora.py` trains the pairwise LoRA
  candidate selector.
- `experiments/eval_owlvit_qwen_round2_voc.py` evaluates the Qwen-based
  Round-2 route already present in the repository.

These Qwen scripts are retained as a distinct experimental route; their
outputs must not be presented as the source of the gradient-boosted fold
table values unless those experiments are rerun and separately reported.

## Reproduction notes

All paths are supplied through command-line arguments. The evaluation scripts
default to at most eight detection candidates, NMS IoU 0.75, and a fallback
threshold of 0.005. VOC uses a detector threshold of 0.05, while COCO uses
0.01. Ground truth is used for offline supervision and metric computation,
not as an online inference input.
