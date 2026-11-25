"""Broadcast video loader: vendor tracklets to arrival-race actors.

Thin provider mapping over the quarantined video path. Positions,
velocities and error flags arrive as canonical tracklets; this module
only selects, validates and converts them. Slices land in order:
freeze selection first, actor mapping next, ball/measured last.
"""

from __future__ import annotations

from typing import Dict, Mapping, Sequence

from src.video.tracklets import TrackPoint


def select_freeze(
    tracks: Mapping[str, Sequence[Sequence[TrackPoint]]],
    t_s: float,
    tol_s: float = 0.05,
) -> Dict[str, TrackPoint]:
    """Freeze-frame selection: provider id -> grid point nearest the event.

    tol_s default 0.05 s is half the 10 Hz canonical grid: event-to-grid
    quantization, never a match window. A freeze inside a tracklet gap,
    or further than tol_s from any sample, omits the actor: the caller
    counts the omission (loaders drop, never invent). Overlapping
    segments are a provider bug; the nearest sample wins, longest
    segment breaks ties.
    """
    out: Dict[str, TrackPoint] = {}
    for pid, segments in tracks.items():
        best: TrackPoint | None = None
        best_key: tuple[float, float] | None = None
        for seg in segments:
            if not seg:
                continue
            if t_s < seg[0].t_s - tol_s or t_s > seg[-1].t_s + tol_s:
                continue
            for p in seg:
                dt = abs(p.t_s - t_s)
                if dt > tol_s:
                    continue
                key = (dt, -float(len(seg)))
                if best_key is None or key < best_key:
                    best_key = key
                    best = p
        if best is not None:
            out[pid] = best
    return out
