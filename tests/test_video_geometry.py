"""Unit tests for broadcast video geometry (hand-computed goldens)."""

import numpy as np
import pytest

from src.video.geometry import (
    apply_homography,
    fit_homography,
    reprojection_error,
)


def test_apply_scale_translate():
    h = np.array([[2.0, 0.0, 10.0], [0.0, 3.0, 5.0], [0.0, 0.0, 1.0]])
    assert apply_homography(h, 4.0, 6.0) == pytest.approx((18.0, 23.0))


def test_apply_perspective_divide():
    h = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.01, 0.0, 1.0]])
    assert apply_homography(h, 100.0, 50.0) == pytest.approx((50.0, 25.0))


def test_apply_point_at_infinity_raises():
    h = np.zeros((3, 3))
    with pytest.raises(ValueError):
        apply_homography(h, 1.0, 1.0)


def test_apply_bad_shape_raises():
    with pytest.raises(ValueError):
        apply_homography(np.eye(2), 1.0, 1.0)


def test_fit_recovers_affine_map():
    src = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    dst = [(10.0, 5.0), (115.0, 5.0), (115.0, 73.0), (10.0, 73.0)]
    h = fit_homography(src, dst)
    assert apply_homography(h, 0.5, 0.5) == pytest.approx((62.5, 39.0))
    assert reprojection_error(h, src, dst) == pytest.approx(0.0, abs=1e-9)


def test_fit_fewer_than_four_raises():
    with pytest.raises(ValueError):
        fit_homography([(0.0, 0.0)], [(10.0, 5.0)])


def test_fit_collinear_raises():
    src = [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0)]
    dst = [(10.0, 5.0), (20.0, 5.0), (30.0, 5.0), (40.0, 5.0)]
    with pytest.raises(ValueError):
        fit_homography(src, dst)
