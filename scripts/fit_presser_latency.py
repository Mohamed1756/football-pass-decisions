"""Fit presser engagement latency on IDSSE (slice 2).

Population: the model's own pick (best_presser_id) per reception,
movers only (speed at event > 1.0 m/s — heading undefined below that).
Instrument fixed once: orientation-state fired on general play
direction (80% anticipation) — it measured motion, not reaction.
The turn-in measures reorientation: onset = first frame in
start+1..start+25 (1 s) where the 3-frame smoothed heading lies
within 45 deg of the direction to the intercept AND smoothed speed
exceeds 1.0 m/s. Pre-orientation read at start-1 (fully pre-event):
already facing means reaction-only latency, unobserved with turn
zero — counted as already-oriented, never averaged in. Stationary
pressers keep the 0.25 s floor (disclosed, never fitted).
"""

import argparse
import math
import statistics
import sys

sys.path.insert(0, ".")

from src.core.geometry import PitchPoint
from src.io.idsse import (
    FRAME_HZ,
    _load_roster,
    _read_passes,
    _read_tracking,
    _reception_point,
    _velocity,
    reception_window,
)
from src.models.pressing.arrival import arrival_margin
from src.models.pressing.types import PressingActor

MATCHES = ["J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WQQ", "J03WR9", "J03WPY"]
ONSET_WINDOW = 25  # 1 s at 25 Hz
COS45 = 0.7071
SPEED_GATE_MS = 1.0


def _comp(m: str) -> str:
    return "000001" if m in ("J03WMX", "J03WN1") else "000002"


def _smooth_heading(trace, f, lo, hi):
    """3-frame smoothed velocity at f from a position trace dict."""
    p0 = trace.get(f - 1)
    p1 = trace.get(f + 1)
    if p0 is None or p1 is None:
        return None
    return ((p1[0] - p0[0]) * FRAME_HZ / 2.0, (p1[1] - p0[1]) * FRAME_HZ / 2.0)


def latency_match(m: str) -> list:
    c = _comp(m)
    base = "/tmp/idsse_raw/DFL"
    mp = f"{base}_02_01_matchinformation_DFL-COM-{c}_DFL-MAT-{m}.xml"
    pp = f"{base}_04_03_positions_raw_observed_DFL-COM-{c}_DFL-MAT-{m}.xml"
    ep = f"{base}_03_02_events_raw_DFL-COM-{c}_DFL-MAT-{m}.xml"
    length, width, teams, names = _load_roster(mp)
    frames, ball, stamps = _read_tracking(pp, teams, length, width)
    passes = _read_passes(ep, stamps, teams, names)
    rows = []
    for p in passes:
        found = _reception_point(ball, frames, p.start_frame, p.target_id)
        if found is None:
            continue
        end_pos, end_frame = found
        w = reception_window(ball, frames, end_frame, p.target_id)
        if w.ball_plus1 is None or w.receiver_plus1 is None:
            continue
        rec = None
        opps = []
        tid_of = {}
        for tid, (pid, pos) in enumerate(frames.get(p.start_frame, {}).items()):
            vel = _velocity(frames, p.start_frame, pid)
            a = PressingActor(
                track_id=tid,
                team_id=teams.get(pid, "unknown"),
                pos_m=PitchPoint(*pos),
                vel_ms=vel,
                provider_id=pid,
            )
            tid_of[tid] = pid
            if pid == p.target_id:
                rec = a
            elif teams.get(pid) != teams.get(p.target_id):
                opps.append(a)
        if rec is None:
            continue
        res = arrival_margin(
            rec,
            opps,
            p.passer_pos_m,
            live_pressers=True,
            measured=(end_pos, (end_frame - p.start_frame) / FRAME_HZ),
        )
        if res.best_presser_id is None:
            continue
        pid = tid_of[res.best_presser_id]
        trace = {
            f: frames.get(f, {}).get(pid)
            for f in range(p.start_frame - 2, p.start_frame + ONSET_WINDOW + 2)
        }
        v0 = _velocity(frames, p.start_frame, pid)
        mover = math.hypot(*v0) > SPEED_GATE_MS
        if not mover:
            rows.append(
                {
                    "match": m,
                    "start_frame": p.start_frame,
                    "complete": p.complete,
                    "mover": False,
                    "latency_s": None,
                    "anticipation": False,
                    "reason": "stationary",
                }
            )
            continue

        # Pre-orientation from fully pre-event frames: facing the
        # intercept already means reaction-only latency (unobserved;
        # turn zero) — counted, never averaged in. Otherwise the onset
        # is the turn-in: first post-event frame inside 45 deg.
        def oriented(f):
            v = _smooth_heading(trace, f, 0, 0)
            pos = trace.get(f)
            if v is None or pos is None or math.hypot(*v) <= SPEED_GATE_MS:
                return None
            ux, uy = end_pos.x - pos[0], end_pos.y - pos[1]
            n = math.hypot(ux, uy)
            sp = math.hypot(*v)
            if n == 0:
                return None
            return (v[0] * ux + v[1] * uy) / (sp * n) >= COS45

        pre = oriented(p.start_frame - 1)
        if pre is None:
            rows.append(
                {
                    "match": m,
                    "start_frame": p.start_frame,
                    "complete": p.complete,
                    "mover": True,
                    "latency_s": None,
                    "anticipation": False,
                    "reason": "unknown-pre",
                }
            )
            continue
        if pre:
            rows.append(
                {
                    "match": m,
                    "start_frame": p.start_frame,
                    "complete": p.complete,
                    "mover": True,
                    "latency_s": None,
                    "anticipation": True,
                    "reason": "already-oriented",
                }
            )
            continue
        onset = None
        for f in range(p.start_frame + 1, p.start_frame + ONSET_WINDOW + 1):
            if oriented(f):
                onset = (f - p.start_frame) / FRAME_HZ
                break
        rows.append(
            {
                "match": m,
                "start_frame": p.start_frame,
                "complete": p.complete,
                "mover": True,
                "latency_s": onset,
                "anticipation": False,
                "reason": "ok" if onset is not None else "unoriented",
            }
        )
    return rows


def main() -> None:
    import pickle

    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", default=",".join(MATCHES))
    ap.add_argument("--bank", action="store_true")
    args = ap.parse_args()
    rows = []
    for m in args.matches.split(","):
        mr = latency_match(m.strip())
        rows.extend(mr)
        print(f"{m.strip()}: {len(mr)} rows")
    movers = [r for r in rows if r["mover"]]
    lat = [r["latency_s"] for r in movers if r["latency_s"] is not None]
    print(f"rows={len(rows)} movers={len(movers)} with-onset={len(lat)}")
    for reason in ("stationary", "already-oriented", "unknown-pre", "unoriented"):
        print(f"{reason}={sum(1 for r in rows if r['reason'] == reason)}")
    if lat:
        print(
            f"latency: median={statistics.median(lat):.3f} "
            f"q25={sorted(lat)[len(lat) // 4]:.3f} "
            f"q75={sorted(lat)[3 * len(lat) // 4]:.3f}"
        )
    if args.bank:
        assert args.matches == ",".join(MATCHES), "bank only full 7-match runs"
        with open("data/pooled/idsse_presser_latency.pkl", "wb") as f:
            pickle.dump(rows, f)
        print(f"banked {len(rows)} rows -> data/pooled/idsse_presser_latency.pkl")


if __name__ == "__main__":
    main()
