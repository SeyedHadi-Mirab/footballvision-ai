"""Half-open source pixel regions and cross-tile suppression."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from math import ceil

from footballvision_cv.models import BoundingBox, Detection


@dataclass(frozen=True)
class Region:
    left: int
    top: int
    right: int
    bottom: int

    def __post_init__(self) -> None:
        if any(type(n) is not int for n in (self.left, self.top, self.right, self.bottom)):
            raise ValueError("region coordinates must be integers")
        if not (0 <= self.left < self.right and 0 <= self.top < self.bottom):
            raise ValueError("region needs non-negative origin and positive area")

    def tiles(self, width: int, height: int, overlap: float) -> Iterator["Region"]:
        validate_grid(width, height, overlap)
        w, h = min(width, self.right - self.left), min(height, self.bottom - self.top)
        for y in _starts(self.top, self.bottom, h, overlap):
            for x in _starts(self.left, self.right, w, overlap):
                yield Region(x, y, x + w, y + h)

    def project(self, d: Detection) -> Detection | None:
        # Ultralytics xyxy is already unletterboxed into the input tile's pixel space.
        b = d.box
        x1, y1 = self.left + max(0.0, b.x_min), self.top + max(0.0, b.y_min)
        x2, y2 = min(self.right, self.left + b.x_max), min(self.bottom, self.top + b.y_max)
        if x1 >= x2 or y1 >= y2:
            return None
        return replace(d, box=BoundingBox(x1, y1, x2, y2))


def _starts(start: int, end: int, size: int, overlap: float) -> Iterator[int]:
    distance = end - size - start
    if not distance:
        yield start
        return
    # Spread the edge adjustment across the grid. Allow up to one percentage
    # point less overlap to avoid a nearly identical extra row or column.
    stride = max(1, min(size, int(size * (1 - overlap + 0.01))))
    steps = ceil(distance / stride)
    for i in range(steps + 1):
        yield start + round(distance * i / steps)


def _iou(a: BoundingBox, b: BoundingBox) -> float:
    w = max(0.0, min(a.x_max, b.x_max) - max(a.x_min, b.x_min))
    h = max(0.0, min(a.y_max, b.y_max) - max(a.y_min, b.y_min))
    area = (a.x_max - a.x_min) * (a.y_max - a.y_min) + (b.x_max - b.x_min) * (b.y_max - b.y_min)
    return w * h / (area - w * h)


def merge_tiles(
    candidates: Iterable[tuple[Region, Detection]], threshold: float
) -> tuple[Detection, ...]:
    """Greedy class-aware NMS across views. YOLO already handles each view internally."""
    kept: list[tuple[Region, Detection]] = []
    for tile, d in sorted(candidates, key=lambda item: item[1].confidence, reverse=True):
        if not any(
            other != tile
            and prior.object_class == d.object_class
            and _iou(prior.box, d.box) > threshold
            for other, prior in kept
        ):
            kept.append((tile, d))
    return tuple(d for _, d in kept)


def validate_grid(width: int, height: int, overlap: float) -> None:
    if (
        type(width) is not int
        or type(height) is not int
        or min(width, height) < 1
        or not 0 <= overlap < 1
    ):
        raise ValueError("positive integer tile dimensions and overlap in [0,1) required")
