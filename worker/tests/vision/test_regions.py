from types import SimpleNamespace

import pytest
from footballvision_cv import BoundingBox, DetectorConfig, Region, YoloDetector


class Frame:
    shape = (100, 150, 3)

    def __getitem__(self, slices):
        y, x = slices
        return x.start, y.start, x.stop, y.stop


class Model:
    names = {0: "person", 32: "sports ball"}

    def predict(self, source, conf, **kwargs):
        assert conf == 0.1

        def result(boxes, scores, classes):
            return SimpleNamespace(boxes=SimpleNamespace(xyxy=boxes, conf=scores, cls=classes))

        if isinstance(source, list):
            assert source == [(10, 20, 90, 100), (70, 20, 150, 100)]
            return [
                result([[62, 5, 78, 25]], [0.6], [0]),
                result([[2, 5, 18, 25]] * 2, [0.9, 0.15], [0, 32]),
            ]
        assert source == (10, 20, 150, 100)
        return [result([[-2, 5, 150, 89], [150, 5, 160, 20]], [0.8, 0.7], [0, 0])]


TEST_REGION = Region(10, 20, 150, 100)


def detector(mode, region=TEST_REGION):
    return YoloDetector(
        DetectorConfig(
            mode=mode,
            region=region,
            device="cpu",
            tile_width=80,
            tile_height=80,
            class_confidence_thresholds={"ball": 0.1},
        ),
        Model(),
    )


def test_offset_clip_and_drop_outside():
    result = detector("crop").detect(Frame(), 0, 0)
    assert [d.box for d in result.detections] == [BoundingBox(10, 25, 150, 100)]


def test_overlapping_views_merge_by_class_and_keep_strongest():
    result = detector("tiled").detect(Frame(), 7, 200)
    assert result.frame_index == 7
    assert [(d.class_id, d.confidence) for d in result.detections] == [(0, 0.9), (32, 0.15)]
    assert all(d.box == BoundingBox(72, 25, 88, 45) for d in result.detections)


@pytest.mark.parametrize("width,height", [(8, 5), (100, 100), (10, 3), (1, 1)])
def test_coverage(width, height):
    tiles = list(Region(3, 5, 24, 17).tiles(width, height, 0.25))
    assert len(set(tiles)) == len(tiles)
    assert {
        (x, y) for t in tiles for x in range(t.left, t.right) for y in range(t.top, t.bottom)
    } == {(x, y) for x in range(3, 24) for y in range(5, 17)}


def test_invalid_regions():
    with pytest.raises(ValueError):
        Region(-1, 0, 2, 2)
    with pytest.raises(ValueError):
        Region(0, 1, 1, 1)
    with pytest.raises(ValueError):
        detector("crop", Region(0, 0, 151, 100)).detect(Frame(), 0, 0)
    with pytest.raises(ValueError):
        DetectorConfig(mode="crop")
    with pytest.raises(ValueError):
        DetectorConfig(region=Region(0, 0, 2, 2))
    for options in ({"overlap": 1}, {"tile_width": 0}, {"nms_iou": -1}):
        with pytest.raises(ValueError):
            DetectorConfig(mode="tiled", region=Region(0, 0, 2, 2), **options)


def test_six_tile_layout_and_last_edge():
    tiles = list(Region(0, 272, 1918, 946).tiles(768, 384, 0.25))
    assert [(t.left, t.top) for t in tiles] == [(x, y) for y in (272, 562) for x in (0, 575, 1150)]


def test_multi_batch_tiles_keep_offsets_and_separate_objects():
    class GridModel:
        names = {0: "person"}

        def predict(self, source, **kwargs):
            views = source if isinstance(source, list) else [source]
            assert len(views) <= 6
            return [
                SimpleNamespace(boxes=SimpleNamespace(xyxy=[[0, 0, 2, 2]], conf=[0.7], cls=[0]))
                for view in views
            ]

    config = DetectorConfig(
        mode="tiled",
        region=Region(0, 0, 140, 20),
        device="cpu",
        tile_width=20,
        tile_height=20,
        overlap=0,
    )
    objects = YoloDetector(config, GridModel()).detect(Frame(), 0, 0).detections
    assert [d.box.x_min for d in objects] == [0, 20, 40, 60, 80, 100, 120]
