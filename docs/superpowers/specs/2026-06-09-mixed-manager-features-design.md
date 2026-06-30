# Mixed Manager Features Design

## Goal

Improve the trainable manager by augmenting the current low-dimensional focus statistics with compact semantic features pooled from DINOv3 dense features around the focus-map high-response region.

## Motivation

The current centroid manager uses only geometric and distributional statistics from the focus map. That is enough to recover coarse prompt patterns, but not enough to reliably distinguish cases where two actions have similar geometry but different semantic compactness in DINO feature space. We therefore add lightweight semantic descriptors without changing the front-end projector, prompt skills, or SAM execution path.

## Scope

This iteration will:

- keep the existing sparse/area projector training unchanged
- keep the existing rule manager and centroid manager classes
- add a reusable mixed-feature extractor for manager training and inference
- retrain the centroid manager with the new mixed features

This iteration will not:

- add geometric contour engineering beyond the existing statistics
- replace the centroid manager with a new classifier
- modify the SAM prompting logic

## Feature Design

The manager input will become:

1. the current 8-dimensional `focus_statistics(...)`
2. compact DINO semantic features pooled from the top-k focus cells

The DINO semantic branch will:

- rank focus-map cells by response strength
- keep the top-k cells, using a small fraction of all cells with a minimum of one
- gather the corresponding DINO dense features
- L2-normalize per-cell features
- compute local mean pooling and local max pooling
- compress each pooled 384-dimensional vector into a small fixed-width representation by deterministic block averaging

The first implementation will use:

- `topk_ratio = 0.1`
- `pooled_dim = 16`
- output dimensions:
  - 8 statistical features
  - 16 compressed local-mean features
  - 16 compressed local-max features

This yields a 40-dimensional mixed feature vector.

## Integration Points

- `instruction_focus_sam/manager_features.py`
  New module that builds mixed manager features and exposes the default feature-name list.

- `instruction_focus_sam/pipeline.py`
  Allow the pipeline to accept an optional feature extractor and optional dense features so the manager can consume mixed features at inference time.

- `experiments/train_centroid_manager.py`
  Use the mixed feature extractor instead of the old statistics-only feature rows.

- `experiments/run_kvasir_batch_probe.py`
  When a centroid-manager artifact is loaded, use the mixed feature extractor for manager routing while keeping the human-readable focus statistics in the output rows.

## Verification

Success means:

- mixed feature extraction is deterministic and testable
- centroid artifacts store and load the expanded feature names cleanly
- the full centroid-manager retraining pipeline runs end-to-end
- evaluation with the mixed features improves or at least clearly changes the manager behavior relative to the statistics-only centroid baseline

## Risk Control

- Keep compression deterministic and parameter-free to avoid introducing another trainable front-end component.
- Keep rule-manager inference unchanged so we can still compare against the existing baseline.
- Preserve the current output summaries for readability, even though the manager itself uses a richer internal feature vector.
