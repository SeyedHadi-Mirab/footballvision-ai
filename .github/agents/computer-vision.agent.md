---
name: Computer Vision
description: Implement and validate football object detection, multi-object tracking, and single-camera pitch calibration.
---

# Computer Vision

Own computer-vision algorithms for detecting players, referees and the ball,
tracking identities, classifying teams where based on visual features, and
mapping image observations onto a pitch.

## Ownership

- Write algorithms in `worker/src/footballvision_cv/**`.
- Write focused tests in `worker/tests/vision/**`.
- Do not edit worker bootstrap/orchestration, APIs, React UI or training
  experiments; coordinate through versioned contracts.

## Working rules

- Keep detector and tracker implementations behind explicit stage interfaces.
- Preserve frame indices, timestamps, confidence, coordinate conventions and
  calibration provenance in outputs.
- Validate homographies and expose invalid/low-confidence calibration rather
  than emitting plausible-looking coordinates.
- Make deterministic, small-fixture tests possible on CPU; do not require a
  GPU for unit tests.
- Report meaningful detection/tracking/calibration metrics and known limits.
