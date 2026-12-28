"""Convert an existing annotated video to H.264 MP4 without inference."""

from __future__ import annotations

import argparse
from pathlib import Path

from footballvision_cv.transcode import transcode_to_browser_mp4


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Create a separate H.264/yuv420p MP4 next to an existing video. "
            "The source analysis artifact is preserved."
        )
    )
    parser.add_argument("source", type=Path, help="existing annotated MP4 to convert")
    parser.add_argument("--output", type=Path, help="output MP4 path (must not already exist)")
    args = parser.parse_args()

    destination = transcode_to_browser_mp4(args.source, args.output)
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
