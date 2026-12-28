"""Command-line entry point for local video detection and tracking."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from footballvision_cv.detector import DetectorConfig, YoloDetector
from footballvision_cv.models import ObjectClass
from footballvision_cv.regions import Region
from footballvision_cv.tracker import ConfidenceTracker, IoUTracker, TrackerConfig
from footballvision_cv.video import analyze_video


def _class_confidence(value: str) -> tuple[str, float]:
    try:
        class_name, raw_threshold = value.split("=", 1)
        threshold = float(raw_threshold)
        if class_name not in {object_class.value for object_class in ObjectClass}:
            raise ValueError
        if not 0 <= threshold <= 1:
            raise ValueError
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "expected CLASS=THRESHOLD, where CLASS is player, referee, or ball "
            "and THRESHOLD is between 0 and 1"
        ) from error
    return class_name, threshold


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="footballvision-cv",
        description="Detect and track football objects in a local video.",
    )
    parser.add_argument("input_video", type=Path)
    parser.add_argument("--annotated-output", type=Path, required=True)
    parser.add_argument("--results-jsonl", type=Path, required=True)
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--image-size", type=int, default=1280)
    parser.add_argument("--confidence-threshold", type=float, default=0.25)
    parser.add_argument(
        "--class-confidence",
        action="append",
        type=_class_confidence,
        default=[],
        metavar="CLASS=THRESHOLD",
        help="per-class override; repeat for player, referee, or ball",
    )
    parser.add_argument("--max-track-age", type=int, default=8)
    parser.add_argument("--min-track-iou", type=float, default=0.05)
    parser.add_argument("--max-center-distance", type=float, default=180.0)
    parser.add_argument("--tracker", choices=("iou", "confidence"), default="iou")
    parser.add_argument("--tracker-high-confidence", type=float, default=0.5)
    parser.add_argument("--tracker-low-confidence", type=float, default=0.1)
    parser.add_argument("--model-version", default="unspecified")
    parser.add_argument("--mode", choices=("full", "crop", "tiled"), default="full")
    parser.add_argument(
        "--region",
        nargs=4,
        type=int,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="Source pixels, right and bottom exclusive",
    )
    parser.add_argument("--tile-width", type=int, default=768)
    parser.add_argument("--tile-height", type=int, default=384)
    parser.add_argument("--overlap", type=float, default=0.25)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        class_thresholds = dict(args.class_confidence)
        detector = YoloDetector(
            DetectorConfig(
                mode=args.mode,
                region=Region(*args.region) if args.region else None,
                tile_width=args.tile_width,
                tile_height=args.tile_height,
                overlap=args.overlap,
                nms_iou=args.nms_iou,
                weights=args.weights,
                confidence_threshold=args.confidence_threshold,
                class_confidence_thresholds=class_thresholds,
                image_size=args.image_size,
                device=args.device,
                model_version=args.model_version,
            )
        )
        tracker_config = TrackerConfig(
            max_age=args.max_track_age,
            min_iou=args.min_track_iou,
            max_center_distance_px=args.max_center_distance,
        )
        tracker = (
            ConfidenceTracker(
                tracker_config,
                high_confidence=args.tracker_high_confidence,
                low_confidence=args.tracker_low_confidence,
            )
            if args.tracker == "confidence"
            else IoUTracker(tracker_config)
        )
        artifact = analyze_video(
            args.input_video,
            args.annotated_output,
            detector,
            tracker,
            results_jsonl_path=args.results_jsonl,
            retain_frames=False,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"footballvision-cv: {error}", file=sys.stderr)
        return 2

    metrics = artifact.as_dict()["metrics"]
    print(json.dumps({"results_jsonl": str(args.results_jsonl), **metrics}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
