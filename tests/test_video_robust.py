"""Unit tests for robust homography (hand-computed goldens)."""

import numpy as np
import pytest

from src.video.geometry import apply_homography, robust_homography

CLEAN_SRC = [
    (0.0, 0.0),
    (1.0, 0.0),
    (1.0, 1.0),
    (0.0, 1.0),
    (0.5, 0.0),
    (0.5, 1.0),
    (0.0, 0.5),
    (1.0, 0.5),
]
CLEAN_DST = [
    (10.0, 5.0),
    (115.0, 5.0),
    (115.0, 73.0),
    (10.0, 73.0),
    (62.5, 5.0),
    (62.5, 73.0),
    (10.0, 39.0),
    (115.0, 39.0),
]
WILD_SRC = [(0.2, 0.3), (0.7, 0.8)]
WILD_DST = [(999.0, 999.0), (-500.0, 300.0)]


def test_robust_ignores_outliers():
    src = CLEAN_SRC + WILD_SRC
    dst = CLEAN_DST + WILD_DST
    h, inliers = robust_homography(src, dst, seed=7)
    assert set(inliers) == set(range(8))
    assert apply_homography(h, 0.5, 0.5) == pytest.approx((62.5, 39.0))


def test_robust_deterministic():
    src = CLEAN_SRC + WILD_SRC
    dst = CLEAN_DST + WILD_DST
    first = robust_homography(src, dst, seed=7)
    second = robust_homography(src, dst, seed=7)
    assert np.allclose(first[0], second[0])
    assert first[1] == second[1]


def test_robust_needs_five_pairs():
    with pytest.raises(ValueError):
        robust_homography(CLEAN_SRC[:4], CLEAN_DST[:4], seed=7)


def test_robust_collinear_raises():
    src = [(0.0, 0.0), (1.0, 1.0), (2.0, 2.0), (3.0, 3.0), (4.0, 4.0)]
    dst = [(10.0, 5.0), (20.0, 5.0), (30.0, 5.0), (40.0, 5.0), (50.0, 5.0)]
    with pytest.raises(ValueError):
        robust_homography(src, dst, seed=7)


def test_robust_tolerates_noisy_consensus():
    noisy_dst = [(x + 0.01, y - 0.01) for x, y in CLEAN_DST]
    h, inliers = robust_homography(CLEAN_SRC, noisy_dst, seed=7)
    assert set(inliers) == set(range(8))
    assert h.shape == (3, 3)
