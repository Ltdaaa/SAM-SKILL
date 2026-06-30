# Dataset Package

This repository includes the lightweight metadata needed to reproduce the SAM-SKILL pipeline:

- `data/qwen_two_round_sft_full_2026-06-12/`: two-round Qwen SFT JSONL splits.
- `data/mixed_two_round_full_2026-06-10/trajectories.jsonl`: two-round prompt trajectory records.
- `data/mixed_two_round_full_2026-06-10/summary.csv`: trajectory summary table.
- `data/mixed_two_round_full_2026-06-10/focus_maps/`: compact focus-map arrays.

The full raw mask cache and model weights are intentionally not committed to Git:

- `data/mixed_two_round_full_2026-06-10/masks/` is about 120 GB.
- Qwen/CLIP/DINO/SAM weights are about 16 GB.

Those files exceed normal GitHub repository limits and should be stored with an external artifact store, object storage, or a controlled server path.
