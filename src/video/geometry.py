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


def fit_homography(src_uv: Sequence[Point], dst_xy: Sequence[Point]) -> np.ndarray:
    """Direct linear transform from >=4 image/pitch correspondences.

    Fails loudly on fewer than 4 pairs or rank-deficient (collinear)
    layouts: a silently degenerate map would poison every downstream
    margin, so no fit is better than a bad fit.
    """
    if len(src_uv) != len(dst_xy):
        raise ValueError("src and dst need equal length")
    if len(src_uv) < 4:
        raise ValueError(f"homography needs >=4 pairs, got {len(src_uv)}")
    rows = []
    for (u, v), (x, y) in zip(src_uv, dst_xy):
        rows.append([-u, -v, -1.0, 0.0, 0.0, 0.0, x * u, x * v, x])
        rows.append([0.0, 0.0, 0.0, -u, -v, -1.0, y * u, y * v, y])
    a = np.array(rows, dtype=float)
    if int(np.linalg.matrix_rank(a)) < 8:
        raise ValueError("correspondences are degenerate (rank < 8)")
    _, _, vt = np.linalg.svd(a)
    h = vt[-1].reshape(3, 3)
    if abs(h[2, 2]) < 1e-12:
        raise ValueError("fitted homography is affine-degenerate (h33 == 0)")
    return np.asarray(h / h[2, 2], dtype=float)


def reprojection_error(
    h: np.ndarray, src_uv: Sequence[Point], dst_xy: Sequence[Point]
) -> float:
    """Worst-case |projected - labelled| distance in meters over the pairs."""
    worst = 0.0
    for (u, v), (x, y) in zip(src_uv, dst_xy):
        px, py = apply_homography(h, u, v)
        worst = max(worst, math.dist((px, py), (x, y)))
    return worst
