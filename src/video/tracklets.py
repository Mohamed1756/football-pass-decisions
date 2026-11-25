"""Broadcast tracklets: timestamped pixel detections to 10 Hz pitch tracks.

Pure resampling stage between registration (geometry) and actors (io).
One homography per call: a camera cut starts a new call upstream, never
a blended map here. No extrapolation ever: grid times outside the
detection span, or across gaps wider than max_gap_s, split the tracklet
instead of inventing presence. Error travels with the sample: base
detection noise plus worst-case sprint displacement to the nearest
observation, so the loader can gate on it later.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.physics.arrival_constants import PRESSER_SPRINT_MAX_SPEED_MS
from src.video.geometry import apply_homography


@dataclass(frozen=True)
class Detection:
    """One vendor sighting: stamped seconds, pixel position, provider flag."""

    t_s: float
    u_px: float
    v_px: float
    suspect: bool = False


@dataclass(frozen=True)
class TrackPoint:
    """One 10 Hz canonical sample with its error and provenance."""

    t_s: float
    x_m: float
    y_m: float
    err_m: float
    suspect: bool
    interpolated: bool


def resample_track(
    detections: Sequence[Detection],
    h: np.ndarray,
    grid_hz: float = 10.0,
    max_gap_s: float = 1.0,
    base_err_m: float = 0.5,
) -> list[list[TrackPoint]]:
    """Resample one sighting history onto the canonical grid, split on gaps.

    max_gap_s default 1.0 s is the reception-conditioning window (the ball
    must meet the runner within 1 s): interpolating beyond it invents
    presence the arrival rule forbids. base_err_m default 0.5 m is the
    largest jitter the arrival instrument demonstrably survives
    (scripts/degrade_idsse.py). Growth rate is the sprint cap: a runner
    cannot be further than max speed times time-from-observation.
    """
    ordered = sorted(detections, key=lambda d: d.t_s)
    pts: list[tuple[float, float, float, bool]] = []
    for d in ordered:
        try:
            x, y = apply_homography(h, d.u_px, d.v_px)
        except ValueError:
            continue  # degenerate projection drops the sighting, never the track
        pts.append((d.t_s, x, y, d.suspect))
    if not pts:
        return []
    t_start = math.floor(pts[0][0] * grid_hz) / grid_hz
    t_end = pts[-1][0]
    n = int(round((t_end - t_start) * grid_hz))
    segments: list[list[TrackPoint]] = []
    current: list[TrackPoint] = []
    for k in range(n + 1):
        g = t_start + k / grid_hz
        prev = next((p for p in reversed(pts) if p[0] <= g + 1e-9), None)
        nxt = next((p for p in pts if p[0] >= g - 1e-9), None)
        if prev is None or nxt is None or nxt[0] - prev[0] > max_gap_s:
            if current:
                segments.append(current)
                current = []
            continue
        if abs(nxt[0] - prev[0]) < 1e-9:
            t, x, y, s = prev
            current.append(TrackPoint(g, x, y, base_err_m, s, False))
            continue
        (_, x0, y0, s0), (t1, x1, y1, s1) = prev, nxt
        span = t1 - prev[0]
        alpha = (g - prev[0]) / span
        dt_near = min(g - prev[0], t1 - g)
        current.append(
            TrackPoint(
                g,
                x0 + alpha * (x1 - x0),
                y0 + alpha * (y1 - y0),
                base_err_m + PRESSER_SPRINT_MAX_SPEED_MS * dt_near,
                s0 or s1,
                True,
            )
        )
    if current:
        segments.append(current)
    return segments


def track_velocity(segment: Sequence[TrackPoint], index: int) -> tuple[float, float]:
    """Central-difference velocity on stamped deltas; (0,0) at edges.

    Same convention as both tracking loaders (idsse, skillcorner): body
    velocity at the data edge carries no directional information.
    """
    if index <= 0 or index >= len(segment) - 1:
        return (0.0, 0.0)
    before, after = segment[index - 1], segment[index + 1]
    dt = after.t_s - before.t_s
    if dt <= 1e-6:
        return (0.0, 0.0)
    return (
        round((after.x_m - before.x_m) / dt, 2),
        round((after.y_m - before.y_m) / dt, 2),
    )
