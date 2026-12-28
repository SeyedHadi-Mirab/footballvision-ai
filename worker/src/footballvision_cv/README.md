# Detection and tracking stages

`YoloDetector` wraps an Ultralytics-compatible pretrained YOLO model and
returns typed `FrameDetections` in absolute pixel coordinates. Configure a
lower `class_confidence_thresholds={"ball": ...}` for small/distant footballs
and increase `image_size` when the source resolution contains very small
players or balls. These are tuning controls, not accuracy guarantees. The
detector maps common `person` and `sports ball` labels automatically; provide
`class_map` for custom player/referee/ball class IDs.

Set `device="cpu"` or `device="cuda"` to select execution explicitly.
`device="auto"` selects CUDA when PyTorch reports that it is available and
otherwise uses CPU. The model weights, configured version, thresholds, input
size and selected device are included in output provenance.

`IoUTracker` matches only within object classes, predicts centers from recent
motion, and retains tracks for `max_age` missed frames. This helps with short
occlusions and gradual camera movement, but does not perform appearance-based
re-identification or global camera-motion compensation. Abrupt pans, long
occlusions and crowded crossings can still cause identity switches.

`analyze_video` writes an annotated MP4 and returns a versioned
`DetectionArtifact`; pass `results_json_path` to also persist the structured
frame results. Runtime inference requires Ultralytics and PyTorch. Video input
and annotated output additionally require OpenCV. They are loaded lazily so
mock-based CPU tests do not download weights or require GPU/CV libraries.
