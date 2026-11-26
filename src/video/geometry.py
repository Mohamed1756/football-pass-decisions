"""Broadcast video geometry: image pixels to canonical pitch meters.

Pure boundary of the video path. Same inputs give same outputs: no I/O,
no vendor calls, no tracker state. Downstream loaders map these meters
onto PressingActors; models/ never imports video/.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

Point = Tuple[float, float]


def apply_homography(h: np.ndarray, u_px: float, v_px: float) -> Point:
    """Project one image point to pitch meters through a 3x3 homography."""
    if h.shape != (3, 3):
        raise ValueError(f"homography must be 3x3, got shape {h.shape}")
    w = h[2, 0] * u_px + h[2, 1] * v_px + h[2, 2]
    if abs(w) < 1e-12:
        raise ValueError("image point maps to infinity (w == 0)")
    x = (h[0, 0] * u_px + h[0, 1] * v_px + h[0, 2]) / w
    y = (h[1, 0] * u_px + h[1, 1] * v_px + h[1, 2]) / w
    return (float(x), float(y))


def _point_line_spread(pts: Sequence[Point]) -> float:
    """Largest distance of any point from the line through the farthest pair.

    Zero means all points coincide or share a line: a pitch map fit on them
    hallucinates every off-line meter, so the caller must refuse. Absolute
    1e-9 floor suits pixel and meter inputs alike; legitimate pitch layouts
    spread meters, degenerates measure exactly zero.
    """
    far_a = 0
    far_b = 1
    far_d = -1.0
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d = math.dist(pts[i], pts[j])
            if d > far_d:
                far_d, far_a, far_b = d, i, j
    (x0, y0), (x1, y1) = pts[far_a], pts[far_b]
    dx, dy = x1 - x0, y1 - y0
    norm = math.hypot(dx, dy)
    if norm == 0.0:
        return 0.0
    worst = 0.0
    for x, y in pts:
        worst = max(worst, abs(dy * x - dx * y + x1 * y0 - y1 * x0) / norm)
    return worst


def _dlt(src_uv: Sequence[Point], dst_xy: Sequence[Point]) -> np.ndarray:
    """Raw direct linear transform: least-squares solve, no validation."""
    rows = []
    for (u, v), (x, y) in zip(src_uv, dst_xy):
        rows.append([-u, -v, -1.0, 0.0, 0.0, 0.0, x * u, x * v, x])
        rows.append([0.0, 0.0, 0.0, -u, -v, -1.0, y * u, y * v, y])
    a = np.array(rows, dtype=float)
    _, _, vt = np.linalg.svd(a)
    h = vt[-1].reshape(3, 3)
    if abs(h[2, 2]) < 1e-12:
        raise ValueError("fitted homography is affine-degenerate (h33 == 0)")
    return np.asarray(h / h[2, 2], dtype=float)


def fit_homography(src_uv: Sequence[Point], dst_xy: Sequence[Point]) -> np.ndarray:
    """Direct linear transform from >=4 image/pitch correspondences.

    Exact interpolator: the caller promises a well-posed layout, verified
    here by point spread (collinear inputs hallucinate off-line meters)
    and by post-fit residual (the map must reproduce its own pairs).
    Fails loudly either way: no fit is better than a bad fit.
    """
    if len(src_uv) != len(dst_xy):
        raise ValueError("src and dst need equal length")
    if len(src_uv) < 4:
        raise ValueError(f"homography needs >=4 pairs, got {len(src_uv)}")
    if _point_line_spread(src_uv) < 1e-9:
        raise ValueError("source points are collinear")
    if _point_line_spread(dst_xy) < 1e-9:
        raise ValueError("destination points are collinear")
    h = _dlt(src_uv, dst_xy)
    try:
        residual = reprojection_error(h, src_uv, dst_xy)
    except ValueError as exc:
        raise ValueError("fitted homography maps a pair to infinity") from exc
    if residual > 1e-6:
        raise ValueError(f"fit residual too large: {residual:.3e} m")
    return h


def reprojection_error(
    h: np.ndarray, src_uv: Sequence[Point], dst_xy: Sequence[Point]
) -> float:
    """Worst-case |projected - labelled| distance in meters over the pairs."""
    worst = 0.0
    for (u, v), (x, y) in zip(src_uv, dst_xy):
        px, py = apply_homography(h, u, v)
        worst = max(worst, math.dist((px, py), (x, y)))
    return worst


def robust_homography(
    src_uv: Sequence[Point],
    dst_xy: Sequence[Point],
    threshold_m: float = 0.5,
    max_trials: int = 200,
    seed: int = 7,
) -> tuple[np.ndarray, tuple[int, ...]]:
    """RANSAC homography: consensus set within threshold_m, refit on inliers.

    Broadcast line detections carry outliers; least squares trusts them all.
    Five pairs minimum: four always fit themselves exactly, so fewer cannot
    expose an outlier. Deterministic for a fixed seed. Default 0.5 m is the
    largest jitter the arrival instrument demonstrably survives
    (scripts/degrade_idsse.py: rank-0 0.948, d1 drift -0.018 at 0.5 m).
    Minimal samples with an affine-dependent fourth point fit exactly yet
    generalize poorly (SVD min-norm phantom); the consensus vote discards
    them, but tiny pools with few well-posed samples need a bigger budget.
    """
    if len(src_uv) != len(dst_xy):
        raise ValueError("src and dst need equal length")
    n = len(src_uv)
    if n < 5:
        raise ValueError(f"robust fit needs >=5 pairs to expose outliers, got {n}")
    rng = np.random.default_rng(seed)
    best: list[int] = []
    for _ in range(max_trials):
        sample = [int(i) for i in rng.choice(n, size=4, replace=False)]
        try:
            h = fit_homography([src_uv[i] for i in sample], [dst_xy[i] for i in sample])
            errs = [
                math.dist(apply_homography(h, u, v), (x, y))
                for (u, v), (x, y) in zip(src_uv, dst_xy)
            ]
        except ValueError:
            continue
        inliers = [i for i, e in enumerate(errs) if e <= threshold_m]
        if len(inliers) > len(best):
            best = inliers
            if len(best) == n:
                break
    if len(best) < 4:
        raise ValueError("no homography consensus within threshold")
    in_src = [src_uv[i] for i in best]
    in_dst = [dst_xy[i] for i in best]
    if _point_line_spread(in_src) < 1e-9 or _point_line_spread(in_dst) < 1e-9:
        raise ValueError("consensus is collinear")
    # Least squares, not the exact interpolator: inliers carry detection
    # noise by construction (they passed a threshold, not an identity).
    # Consensus is the validation; a residual gate here would reject
    # every noisy consensus, including the true one.
    return _dlt(in_src, in_dst), tuple(best)
