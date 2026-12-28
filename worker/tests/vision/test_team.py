from __future__ import annotations

import pytest
from footballvision_cv import (
    BoundingBox,
    Detection,
    ObjectClass,
    TeamColorClassifier,
    TeamColorConfig,
)


class Image:
    def __init__(self) -> None:
        self.shape = (80, 100, 3)
        self.pixels = [[[0, 180, 0] for _ in range(100)] for _ in range(80)]
        for y in range(20, 45):
            for x in range(10, 40):
                self.pixels[y][x] = [0, 0, 255]
            for x in range(60, 90):
                self.pixels[y][x] = [255, 255, 255]

    def __getitem__(self, point: tuple[int, int]) -> list[int]:
        y, x = point
        return self.pixels[y][x]


def player(track_id: int, box: tuple[int, int, int, int]) -> Detection:
    return Detection(ObjectClass.PLAYER, 0.9, BoundingBox(*box), 0, track_id)


def test_color_classifier_separates_two_match_teams_and_applies_corrections() -> None:
    image = Image()
    classifier = TeamColorClassifier()
    players = (player(4, (5, 5, 45, 70)), player(9, (55, 5, 95, 70)))
    classifier.observe(image, players)

    assignments = classifier.calibrate()

    assert set(assignments) == {4, 9}
    assert assignments[4].team_id != assignments[9].team_id
    correction = classifier.correct(4, assignments[9].team_id)
    assert correction.source == "manual"
    assert correction.confidence == 1
    assert classifier.provenance()["manual_corrections"] == 1


def test_classifier_ignores_referee_and_untracked_detections() -> None:
    classifier = TeamColorClassifier()
    referee = Detection(ObjectClass.REFEREE, 0.9, BoundingBox(5, 5, 45, 70), 1, 2)
    untracked = Detection(ObjectClass.PLAYER, 0.9, BoundingBox(55, 5, 95, 70), 0)
    classifier.observe(Image(), (referee, untracked))

    assert classifier.provenance()["track_count"] == 0
    with pytest.raises(ValueError, match="at least two"):
        classifier.calibrate()


def test_classifier_rejects_indistinguishable_uniform_colors() -> None:
    image = Image()
    for y in range(20, 45):
        for x in range(60, 90):
            image.pixels[y][x] = [0, 0, 255]
    classifier = TeamColorClassifier()
    classifier.observe(image, (player(4, (5, 5, 45, 70)), player(9, (55, 5, 95, 70))))

    with pytest.raises(ValueError, match="do not separate"):
        classifier.calibrate()


def test_correction_requires_an_observed_player_and_valid_team() -> None:
    classifier = TeamColorClassifier()
    classifier.observe(Image(), (player(4, (5, 5, 45, 70)),))

    with pytest.raises(ValueError, match="unknown player"):
        classifier.correct(9, "team_a")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="team_id"):
        classifier.correct(4, "referee")  # type: ignore[arg-type]


def test_team_color_config_validates_thresholds_and_iterations() -> None:
    with pytest.raises(ValueError):
        TeamColorConfig(minimum_centroid_distance=0)
    with pytest.raises(ValueError):
        TeamColorConfig(minimum_confidence=1.1)
    with pytest.raises(ValueError):
        TeamColorConfig(iterations=0)
