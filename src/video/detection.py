"""Broadcast line detection: pixels to pitch-marking points, pure numpy.

White-mask segmentation, Hough line voting, pairwise intersections.
No learned weights, no new dependency. Output feeds robust_homography
as correspondences; absence of lines is data (return [], never raise),
the fit decides what is fittable. Motion blur and night games are open,
not handled: acceptance measures them, this module does not claim them.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]
Line = Tuple[float, float]


def grass_mask(img: np.ndarray) -> np.ndarray:
    """Grass pixels: green-dominant and lit.

    Separates pitch from stands, boards, kits and sky on hue, not
    brightness (floodlights and stripes shift brightness, not hue).
    Thresholds from the SNMOT-116 diagnose (frame 56% grass, line
    neighborhoods off-grass at median 0.0).
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected HxWx3 uint8, got shape {img.shape}")
    px = img.astype(np.int16)
    r, g, b = px[:, :, 0], px[:, :, 1], px[:, :, 2]
    out: np.ndarray = (g > r + 15) & (g > b + 15) & (g >= 80)
    return out


def near_grass(grass: np.ndarray, radius_px: float) -> np.ndarray:
    """Dilation of the grass mask by radius: box sum via integral image."""
    if radius_px <= 0:
        return grass
    r = int(math.ceil(radius_px))
    h, w = grass.shape
    padded = np.zeros((h + 2 * r + 1, w + 2 * r + 1), dtype=np.int32)
    padded[1 : 1 + h + 2 * r, 1 : 1 + w + 2 * r] = np.pad(grass.astype(np.int32), r)
    integ = padded.cumsum(axis=0).cumsum(axis=1)
    yy, xx = np.mgrid[0:h, 0:w]
    box = (
        integ[yy + 2 * r + 1, xx + 2 * r + 1]
        - integ[yy, xx + 2 * r + 1]
        - integ[yy + 2 * r + 1, xx]
        + integ[yy, xx]
    )
    out: np.ndarray = box > 0
    return out


def white_mask(img: np.ndarray) -> np.ndarray:
    """near-white pixels: low saturation and bright.

    Mow stripes shift green brightness but stay saturated; white paint
    stays unsaturated from glare down to stadium shadow (~150).
    """
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"expected HxWx3 uint8, got shape {img.shape}")
    px = img.astype(np.int16)
    spread = px.max(axis=2) - px.min(axis=2)
    level = px.min(axis=2)
    out: np.ndarray = (spread <= 40) & (level >= 150)
    return out


def _line_distance(a: Line, b: Line) -> tuple[float, float]:
    """(rho, theta) separation, accounting for the (rho,theta)~(-rho,theta+pi) identity."""
    dr = abs(a[0] - b[0])
    dt = abs(a[1] - b[1])
    dt = min(dt, math.pi - dt)
    dr2 = abs(a[0] + b[0])
    dt2 = abs(abs(a[1] - b[1]) - math.pi)
    dt2 = min(dt2, math.pi - dt2)
    if (dr2, dt2) < (dr, dt):
        return dr2, dt2
    return dr, dt


def detect_lines(
    img: np.ndarray,
    theta_step_deg: float = 1.0,
    min_frac: float = 0.4,
    min_abs_votes: int = 50,
    grass_radius_px: float | None = 8.0,
) -> List[Line]:
    """Hough lines through white pixels: (rho_px, theta_rad), NMS'd.

    Voters are white pixels within grass_radius_px of grass (boards,
    kits, stands vote nowhere): None disables the gate. Peak threshold
    is relative to the accumulator max (exposure-proof) with an
    absolute floor so blank frames yield nothing instead of noise.
    theta 1-degree steps; rho 1 px.
    """
    mask = white_mask(img)
    if grass_radius_px is not None:
        mask = mask & near_grass(grass_mask(img), grass_radius_px)
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    thetas = np.deg2rad(np.arange(0.0, 180.0, theta_step_deg))
    r_max = math.hypot(w, h)
    acc = np.zeros((int(2 * r_max) + 1, len(thetas)), dtype=np.int32)
    for t, th in enumerate(thetas):
        rhos = xs * math.cos(th) + ys * math.sin(th)
        idx = np.clip((rhos + r_max).astype(int), 0, acc.shape[0] - 1)
        np.add.at(acc[:, t], idx, 1)
    thresh = max(min_abs_votes, min_frac * float(acc.max()))
    peaks = [
        (acc[r, t], r - r_max, float(thetas[t]))
        for r in range(acc.shape[0])
        for t in range(acc.shape[1])
        if acc[r, t] >= thresh
    ]
    peaks.sort(key=lambda p: -p[0])
    kept: List[Line] = []
    for _, rho, theta in peaks:
        cand = (float(rho), float(theta))
        # Merge twins closer than a marking width: a thick line votes its
        # edges as parallel pairs (~width apart). Distinct pitch markings
        # sit tens of px apart, so 8 px merges twins, never neighbours.
        if all(
            dr > 8.0 or dt > math.radians(3.0)
            for dr, dt in (_line_distance(cand, k) for k in kept)
        ):
            kept.append(cand)
    return kept


def line_intersections(
    lines: Sequence[Line], w_px: int, h_px: int, dedupe_px: float = 4.0
) -> List[Point]:
    """Pairwise intersections inside the frame, deduplicated."""
    pts: List[Point] = []
    for i in range(len(lines)):
        for j in range(i + 1, len(lines)):
            r1, t1 = lines[i]
            r2, t2 = lines[j]
            det = math.cos(t1) * math.sin(t2) - math.cos(t2) * math.sin(t1)
            if abs(det) < 1e-9:
                continue
            x = (r1 * math.sin(t2) - r2 * math.sin(t1)) / det
            y = (math.cos(t1) * r2 - math.cos(t2) * r1) / det
            if 0.0 <= x <= w_px and 0.0 <= y <= h_px:
                if all(math.dist((x, y), q) > dedupe_px for q in pts):
                    pts.append((x, y))
    return pts
