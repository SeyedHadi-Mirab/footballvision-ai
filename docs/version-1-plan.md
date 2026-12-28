# Version 1 development plan

This plan carries the repository roadmap forward from the completed detection
vertical slice. The shared requirements and architecture remain authoritative.

## Detection reference

Use the saved crop-1280 run as the provisional person-detection reference for
the provided match clip. Keep full-frame, crop and tiled inference selectable
for comparisons. Tiled inference remains experimental for ball detection. Its
raw coverage counts are detector outputs and are not active-ball accuracy.

The proposed region `(0, 272, 1918, 946)` was reviewed across the clip and
leaves headroom above the player detections. Review it again for another
camera or match before reuse.

The source frames for manual labels already exist in
`.data/experiments/annotation-30/`. Reuse them as the first evaluation set.
Keep the images and resulting labels outside Git.

## Work sequence

1. **Advanced tracking.** Add an interchangeable tracker, compare it against
   the IoU baseline on identical detections, and use manual identity labels to
   check fragmentation and identity merges. The optional two-pass confidence
   tracker is an experiment until that review is complete.
2. **Team classification.** Extract player appearance features, calibrate
   match-level team assignments, keep referee labels separate, and represent
   manual corrections explicitly.
3. **Ground-truth evaluation.** Define an annotation schema for the prepared
   images, provide a correction workflow, validate labels, and report
   detection and tracking metrics separately from model output counts.
4. **Backend and worker integration.** Connect versioned job configuration,
   local execution, progress and cancellation, and publish immutable run
   artifacts through the existing API boundaries.
5. **Interactive dashboard.** Add match and job views, video overlays,
   track/team filters, annotation and correction surfaces, and analysis
   visualizations against versioned artifacts.
6. **End-to-end verification.** Exercise upload through persisted analysis,
   verify error and recovery paths, document local CUDA setup, and report
   measured runtime and quality against the labeled set.

## Current branch state

- `feature/pitch-tiled-inference` contains the completed spatial inference
  modes and their comparison evidence.
- `feature/version-1` starts from that completed feature commit.
- The optional confidence tracker is currently implemented on the Version 1
  branch. Its offline crop-1280 comparison is saved under
  `.data/experiments/confidence-tracker/` and needs identity-level review.
- The two-cluster jersey-color stage is implemented as an optional CV module.
  Its local unsupervised crop-1280 calibration is saved under
  `.data/experiments/team-classification/` and has no ground-truth score.
- A browser annotation workspace reuses the 30 prepared PNGs and exports the
  versioned ground-truth JSON format. A Python evaluator reports per-class
  detection metrics and player ID switches for labeled frames. The annotation
  set still needs manual labels before those metrics can be produced.

Backend and worker execution integration and the artifact-backed match
dashboard remain open. The current annotation page is a local review tool and
does not yet use the match API.
