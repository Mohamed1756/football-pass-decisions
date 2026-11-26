"""Unit tests for the canonical pitch template (hand-computed FIFA geometry)."""

from src.video.pitch_template import CIRCLES, SEGMENTS, SPOTS, seg_intersection


def test_corners_and_center():
    assert SEGMENTS["Side line top"] == [(0.0, 0.0), (105.0, 0.0)]
    assert SEGMENTS["Side line bottom"] == [(0.0, 68.0), (105.0, 68.0)]
    assert SEGMENTS["Side line left"] == [(0.0, 0.0), (0.0, 68.0)]
    assert SEGMENTS["Side line right"] == [(105.0, 0.0), (105.0, 68.0)]
    assert SEGMENTS["Middle line"] == [(52.5, 0.0), (52.5, 68.0)]
    assert SPOTS["Center mark"] == (52.5, 34.0)


def test_box_dimensions():
    assert SEGMENTS["Big rect. left top"] == [(0.0, 13.84), (16.5, 13.84)]
    assert SEGMENTS["Big rect. left main"] == [(16.5, 13.84), (16.5, 54.16)]
    assert SEGMENTS["Big rect. right main"] == [(88.5, 13.84), (88.5, 54.16)]
    assert SEGMENTS["Small rect. left top"] == [(0.0, 24.84), (5.5, 24.84)]
    assert SPOTS["Left penalty mark"] == (11.0, 34.0)
    assert SPOTS["Right penalty mark"] == (94.0, 34.0)


def test_intersections_derive_corners():
    assert seg_intersection([(0.0, 0.0), (105.0, 0.0)], [(0.0, 0.0), (0.0, 68.0)]) == (
        0.0,
        0.0,
    )
    assert seg_intersection(
        [(16.5, 13.84), (16.5, 54.16)], [(0.0, 13.84), (16.5, 13.84)]
    ) == (16.5, 13.84)
    assert seg_intersection([(0.0, 0.0), (105.0, 0.0)], [(0.0, 0.0), (0.0, 68.0)]) == (
        0.0,
        0.0,
    )
    assert seg_intersection([(0.0, 0.0), (1.0, 0.0)], [(0.0, 1.0), (1.0, 1.0)]) is None


def test_circle_geometry():
    c, r, pts = CIRCLES["Circle central"]
    assert c == (52.5, 34.0) and r == 9.15 and len(pts) == 64
    import math

    assert all(abs(math.dist(p, c) - r) < 0.02 for p in pts)
    arc = CIRCLES["Circle left"][2]
    assert all(p[0] >= 16.5 - 0.02 for p in arc)
    assert abs(math.dist(SPOTS["Left penalty mark"], (52.5, 34.0)) - 41.5) < 1e-9
