"""Unit tests for broadcast freeze selection (hand-built tracklets)."""

import pytest

from src.io.broadcast_video import select_freeze
from src.video.tracklets import TrackPoint


def _pt(t, x=0.0, suspect=False, interp=False):
    return TrackPoint(t, x, 0.0, 0.5, suspect, interp)


def test_exact_hit_returns_point():
    tracks = {"p1": [[_pt(0.0), _pt(0.1, 1.0), _pt(0.2, 2.0)]]}
    out = select_freeze(tracks, 0.1)
    assert out["p1"].x_m == pytest.approx(1.0)


def test_freeze_between_grids_picks_nearest():
    tracks = {"p1": [[_pt(0.0), _pt(0.1, 1.0), _pt(0.2, 2.0)]]}
    out = select_freeze(tracks, 0.14)
    assert out["p1"].t_s == pytest.approx(0.1)


def test_gap_over_freeze_omits_actor():
    tracks = {"p1": [[_pt(0.0)], [_pt(2.5, 5.0)]]}
    assert select_freeze(tracks, 1.0) == {}


def test_skew_beyond_tolerance_omits_actor():
    tracks = {"p1": [[_pt(0.0), _pt(0.1, 1.0)]]}
    assert select_freeze(tracks, 0.17) == {}


def test_span_edge_within_tolerance_kept():
    tracks = {"p1": [[_pt(0.0), _pt(0.1, 1.0)]]}
    out = select_freeze(tracks, 0.14)
    assert out["p1"].t_s == pytest.approx(0.1)


def test_empty_and_missing_ids():
    assert select_freeze({}, 1.0) == {}
    tracks = {"p1": [[_pt(0.0)]]}
    assert select_freeze(tracks, 5.0) == {}
