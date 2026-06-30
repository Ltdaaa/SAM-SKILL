# Centroid Manager Calibration Design

## Goal

Introduce a lightweight trainable manager that routes `point`, `box`, and `point_box` prompts using the focus-map statistics produced by the current CLIP-DINO-SAM pipeline, without changing the front-end alignment training, prompt skills, or SAM execution path.

## Problem

After the sparse-and-area alignment upgrade, the focus map quality improved and oracle prompt IoU increased, but the rule-based manager no longer matched the new feature distribution. This created a gap where the prompt generator could achieve better actions than the deployed manager selected.

## Recommended Approach

Use the existing `CentroidManager` as the first trainable scheduler:

- Inputs: the current `focus_statistics(...)` feature vector
- Labels: `oracle_action` from prompt-action evaluation
- Model: nearest-centroid classifier over the three actions
- Artifact: a small JSON file containing feature names and class centroids

This keeps the manager simple, trainable, and directly tied to measurable prompt quality.

## Why This Approach

Compared with re-tuning the current thresholds, a centroid manager is still lightweight but clearly trainable. Compared with a larger classifier, it avoids overfitting and keeps the method easy to explain in the paper: the manager learns action prototypes in focus-feature space and dispatches the closest skill at inference time.

## Scope

This iteration will:

- keep the current projector, focus-map generation, prompt skills, and SAM executor unchanged
- train a centroid manager from real Kvasir samples using oracle skill labels
- support loading the trained manager artifact in the existing batch probe script
- compare rule-based and centroid-based manager performance on the current observation split

This iteration will not:

- change the front-end loss again
- introduce a larger classifier
- redesign prompt generation
- change the current evaluation metric definitions

## Data Flow

1. Load the trained projector artifact.
2. For each training sample, run CLIP encoding, DINO dense extraction, projector mapping, and focus-map generation.
3. Compute `focus_statistics(...)`.
4. Run all three prompt actions against SAM and derive `oracle_action`.
5. Fit `CentroidManager(feature_names)` with `focus_features -> oracle_action`.
6. Save the fitted centroid manager as a reusable artifact.
7. During evaluation, load that artifact and swap it into `InstructionFocusSamPipeline`.

## Training Split Policy

To avoid direct manager leakage on the current observation set, the centroid manager should be fit on the full Kvasir sample range except the 5-sample observation window currently used for comparison (`start_index=20`, `count=5`). The projector may still be trained on all Kvasir samples; this step only isolates manager fitting from direct label reuse on the evaluation rows.

## Implementation Units

- `instruction_focus_sam/manager.py`
  Add centroid-manager serialization helpers and a shared feature-name constant.

- `experiments/train_centroid_manager.py`
  New script that builds focus-feature rows and oracle labels, fits the centroid manager, and saves a JSON artifact plus summary.

- `experiments/run_kvasir_batch_probe.py`
  Add optional loading of a trained centroid manager artifact while preserving the current rule-based default path.

- `tests/test_manager_and_pipeline.py`
  Add unit tests for centroid-manager artifact round-tripping and action recovery after load.

## Verification

Success means:

- the new manager artifact can be trained and loaded cleanly
- the batch probe can run with either rule-based or centroid manager
- centroid-manager evaluation improves `manager_oracle_match_rate` and ideally recovers or improves `mean_manager_iou` relative to the rule-based manager under the same projector

## Risks

- The current feature vector may still be too coarse, in which case centroid routing may not fully recover oracle choices.
- If class balance is poor, one centroid may dominate. The summary output should therefore include label counts.
- Because the projector was trained on all Kvasir samples, the observation split remains a “final effect” view rather than a strict unseen generalization benchmark.

## Decision

Proceed with the centroid-manager calibration as the minimal trainable scheduler. Only move to a larger manager model if this lightweight version fails to recover the manager-oracle gap.
