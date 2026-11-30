"""Unit tests for broadcast tracklets (hand-computed goldens)."""

import numpy as np
import pytest

from src.video.tracklets import Detection, resample_track, track_velocity

IDENTITY_H = np.eye(3)


def test_resample_linear_midpoint():
    dets = [Detection(0.0, 0.0, 0.0), Detection(0.2, 2.0, 0.0)]
    (seg,) = resample_track(dets, IDENTITY_H)
    assert [p.t_s for p in seg] == pytest.approx([0.0, 0.1, 0.2])
    assert [p.x_m for p in seg] == pytest.approx([0.0, 1.0, 2.0])
    assert [p.y_m for p in seg] == pytest.approx([0.0, 0.0, 0.0])
    assert [p.interpolated for p in seg] == [False, True, False]
    assert [p.err_m for p in seg] == pytest.approx([0.5, 0.5 + 8.5 * 0.1, 0.5])


def test_resample_splits_on_gap():
    dets = [Detection(0.0, 0.0, 0.0), Detection(2.5, 5.0, 0.0)]
    segs = resample_track(dets, IDENTITY_H)
    assert len(segs) == 2
    assert [p.t_s for p in segs[0]] == [0.0]
    assert [p.t_s for p in segs[1]] == [2.5]


def test_resample_never_extrapolates():
    dets = [Detection(0.05, 0.0, 0.0), Detection(0.15, 2.0, 0.0)]
    (seg,) = resample_track(dets, IDENTITY_H)
    assert [p.t_s for p in seg] == pytest.approx([0.1])
    assert seg[0].x_m == pytest.approx(1.0)
    assert seg[0].y_m == pytest.approx(0.0)


def test_suspect_propagates_to_interpolated():
    dets = [Detection(0.0, 0.0, 0.0), Detection(0.2, 2.0, 0.0, suspect=True)]
    (seg,) = resample_track(dets, IDENTITY_H)
    assert [p.suspect for p in seg] == [False, True, True]


def test_skips_degenerate_projection():
    h = np.zeros((3, 3))
    assert resample_track([Detection(0.0, 1.0, 1.0)], h) == []


def test_empty_and_single_detection():
    assert resample_track([], IDENTITY_H) == []
    (seg,) = resample_track([Detection(0.2, 3.0, 4.0)], IDENTITY_H)
    assert [(p.x_m, p.y_m) for p in seg] == [(3.0, 4.0)]


def test_velocity_central_difference_and_edges():
    dets = [
        Detection(0.0, 0.0, 0.0),
        Detection(0.1, 1.0, 0.0),
        Detection(0.2, 2.0, 0.0),
    ]
    (seg,) = resample_track(dets, IDENTITY_H)
    assert track_velocity(seg, 1) == (10.0, 0.0)
    assert track_velocity(seg, 0) == (0.0, 0.0)
    assert track_velocity(seg, 2) == (0.0, 0.0)
