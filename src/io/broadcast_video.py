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


# Reception rule mirrors src/io/idsse._reception_point: first ball
# position within 2 m of the target inside 1 s of flight. Same numbers,
# same conditioning; the banked IDSSE pools and this loader agree on
# what counts as a reception.
RECEPTION_WINDOW_S: float = 1.0
RECEPTION_RADIUS_M: float = 2.0


@dataclass(frozen=True)
class BroadcastFreeze:
    """One scored freeze: actors, omissions, and how time was sourced.

    time_source travels with the row (retention.md precedent: provenance,
    not input): "measured" where the ball track was seen, "frozen"
    where the flight equation stands in.
    """

    actors: Tuple[PressingActor, ...]
    omitted: Tuple[str, ...]
    measured: Tuple[PitchPoint, float] | None
    time_source: str


def measured_reception(
    ball_tracks: Sequence[Sequence[TrackPoint]],
    target_pos_m: PitchPoint,
    start_t_s: float,
    window_s: float = RECEPTION_WINDOW_S,
    within_m: float = RECEPTION_RADIUS_M,
) -> Tuple[PitchPoint, float] | None:
    """Earliest ball sample meeting the target inside the window, if any."""
    best: TrackPoint | None = None
    for seg in ball_tracks:
        for p in seg:
            dt = p.t_s - start_t_s
            if dt < -1e-9 or dt > window_s:
                continue
            if math.dist((p.x_m, p.y_m), (target_pos_m.x, target_pos_m.y)) > within_m:
                continue
            if best is None or p.t_s < best.t_s:
                best = p
    if best is None:
        return None
    return PitchPoint(best.x_m, best.y_m), best.t_s - start_t_s


def load_freeze(
    tracks: Mapping[str, Sequence[Sequence[TrackPoint]]],
    teams: Mapping[str, str],
    ball_tracks: Sequence[Sequence[TrackPoint]],
    target_pid: str,
    t_s: float,
    tol_s: float = 0.05,
) -> BroadcastFreeze:
    """Actors plus reception conditioning at one broadcast freeze."""
    actors, omitted = actors_at_freeze(tracks, teams, t_s, tol_s)
    target = next((a for a in actors if a.provider_id == target_pid), None)
    measured = (
        measured_reception(ball_tracks, target.pos_m, t_s)
        if target is not None
        else None
    )
    return BroadcastFreeze(
        tuple(actors),
        tuple(omitted),
        measured,
        "measured" if measured is not None else "frozen",
    )
