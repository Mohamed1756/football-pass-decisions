"""Broadcast video loader: vendor tracklets to arrival-race actors.

Thin provider mapping over the quarantined video path. Positions,
velocities and error flags arrive as canonical tracklets; this module
only selects, validates and converts them. Slices land in order:
freeze selection first, actor mapping next, ball/measured last.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple

from src.core.geometry import PITCH_LENGTH_M, PITCH_WIDTH_M, PitchPoint
from src.models.pressing.types import PressingActor
from src.video.tracklets import TrackPoint, track_velocity

# Selection error above this marks the actor unusable: double the 0.5 m
# jitter the arrival instrument demonstrably survives
# (scripts/degrade_idsse.py). Arrival already skips pitch-invalid
# opponents, so this degrades to omission, never to a fake zero.
FREEZE_ERR_INVALID_M: float = 1.0


@dataclass(frozen=True)
class FreezePick:
    """One actor at freeze time: the sample plus its segment context."""

    point: TrackPoint
    segment: Tuple[TrackPoint, ...]
    index: int


def select_freeze(
    tracks: Mapping[str, Sequence[Sequence[TrackPoint]]],
    t_s: float,
    tol_s: float = 0.05,
) -> Dict[str, FreezePick]:
    """Freeze-frame selection: provider id -> nearest grid sample in context.

    tol_s default 0.05 s is half the 10 Hz canonical grid: event-to-grid
    quantization, never a match window. A freeze inside a tracklet gap,
    or further than tol_s from any sample, omits the actor: the caller
    counts the omission (loaders drop, never invent). Overlapping
    segments are a provider bug; the nearest sample wins, longest
    segment breaks ties.
    """
    out: Dict[str, FreezePick] = {}
    for pid, segments in tracks.items():
        best: FreezePick | None = None
        best_key: tuple[float, float] | None = None
        for seg in segments:
            if not seg:
                continue
            if t_s < seg[0].t_s - tol_s or t_s > seg[-1].t_s + tol_s:
                continue
            for i, p in enumerate(seg):
                dt = abs(p.t_s - t_s)
                if dt > tol_s:
                    continue
                key = (dt, -float(len(seg)))
                if best_key is None or key < best_key:
                    best_key = key
                    best = FreezePick(p, tuple(seg), i)
        if best is not None:
            out[pid] = best
    return out


def actors_at_freeze(
    tracks: Mapping[str, Sequence[Sequence[TrackPoint]]],
    teams: Mapping[str, str],
    t_s: float,
    tol_s: float = 0.05,
) -> Tuple[List[PressingActor], List[str]]:
    """All providers present at the freeze as actors, plus omitted ids.

    Velocity is central-difference on stamped deltas (loader edge
    convention); suspect samples carry speed_capped so the trust gate
    drops direction downstream; error above FREEZE_ERR_INVALID_M, NaN
    coordinates, or off-pitch positions mark pitch_valid False.
    Unknown teams keep team_id "unknown" (IDSSE convention); the
    per-outlet split refuses unusable sides, not this function.
    """
    picks = select_freeze(tracks, t_s, tol_s)
    actors: List[PressingActor] = []
    for tid, pid in enumerate(sorted(picks)):
        pick = picks[pid]
        vel = track_velocity(pick.segment, pick.index)
        x, y = pick.point.x_m, pick.point.y_m
        valid = (
            math.isfinite(x)
            and math.isfinite(y)
            and 0.0 <= x <= PITCH_LENGTH_M
            and 0.0 <= y <= PITCH_WIDTH_M
            and pick.point.err_m <= FREEZE_ERR_INVALID_M
        )
        actors.append(
            PressingActor(
                track_id=tid,
                team_id=teams.get(pid, "unknown"),
                pos_m=PitchPoint(x, y),
                vel_ms=vel,
                speed_capped=pick.point.suspect,
                pitch_valid=valid,
                provider_id=pid,
            )
        )
    omitted = sorted(set(tracks) - set(picks))
    return actors, omitted


def split_sides(
    actors: Sequence[PressingActor], receiving_team: str
) -> Tuple[List[PressingActor], List[PressingActor]]:
    """Split actors into (receiving side, opposing side) by team identity."""
    mates = [a for a in actors if a.team_id == receiving_team]
    opps = [a for a in actors if a.team_id != receiving_team]
    if not mates or not opps:
        raise ValueError(
            f"unusable sides: {len(mates)} receiving, {len(opps)} opposing"
        )
    return mates, opps
