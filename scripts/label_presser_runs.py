"""Label presser runs behind every banked IDSSE reception (slice 0).

Extraction only, no fitting. For each reception (same conditioning as
scripts/label_retention.py), the nearest two opponents to the intercept
(intent-agnostic — matches what arrival_margin consumes) get a 0-2 s
position trace (51 frames at 25 Hz) with per-run completeness flags.

Pre-registered handling from the edge table:
- spikes: frames where central-difference speed exceeds 8.5 m/s are
  counted per run (same gate as gate_tracking_velocity), never dropped.
- truncation: any missing position in the window flags the run; fit on
  completes, audit the rest (slice 1).
- sync rests on the banked ball-flight fit (Coulomb RMSE 0.035 m,
  idsse_ball_flights.pkl), not on a second instrument here.

Writes data/pooled/idsse_presser_runs.pkl with --bank. Run:
  python3 scripts/label_presser_runs.py [--matches J03WPY] [--bank]
"""

import argparse
import math
import sys

sys.path.insert(0, ".")

from src.core.geometry import PitchPoint
from src.io.idsse import (
    _load_roster,
    _read_passes,
    _read_tracking,
    _reception_point,
    _velocity,
    reception_window,
)
from src.models.pressing.types import PressingActor

MATCHES = ["J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WQQ", "J03WR9", "J03WPY"]
TRACE_FRAMES = 50  # 0-2 s at 25 Hz
SPIKE_MS = 8.5


def _comp(m: str) -> str:
    return "000001" if m in ("J03WMX", "J03WN1") else "000002"


def label_match(m: str) -> tuple:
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
        # No bespoke sync gate here: event-tracking alignment already rests
        # on the banked ball-flight fit (Coulomb RMSE 0.035 m over 2,246
        # segments, idsse_ball_flights.pkl). A second fragile instrument
        # that fires on dribbles and combinations proves nothing.
        rec = None
        opps = []
        for tid, (pid, pos) in enumerate(frames.get(p.start_frame, {}).items()):
            vel = _velocity(frames, p.start_frame, pid)
            a = PressingActor(
                track_id=tid,
                team_id=teams.get(pid, "unknown"),
                pos_m=PitchPoint(*pos),
                vel_ms=vel,
                provider_id=pid,
            )
            if pid == p.target_id:
                rec = a
            elif teams.get(pid) != teams.get(p.target_id):
                opps.append(a)
        if rec is None:
            continue
        opps.sort(
            key=lambda a: math.dist((a.pos_m.x, a.pos_m.y), (end_pos.x, end_pos.y))
        )
        for rank, a in enumerate(opps[:2], start=1):
            pid = a.provider_id
            trace = []
            missing = 0
            spikes = 0
            for f in range(p.start_frame, p.start_frame + TRACE_FRAMES + 1):
                pos = frames.get(f, {}).get(pid)
                if pos is None:
                    trace.append(None)
                    missing += 1
                    continue
                trace.append((round(pos[0], 2), round(pos[1], 2)))
                v = _velocity(frames, f, pid)
                if math.hypot(*v) > SPIKE_MS:
                    spikes += 1
            rows.append(
                {
                    "match": m,
                    "start_frame": p.start_frame,
                    "target_id": p.target_id,
                    "complete": p.complete,
                    "presser_pid": pid,
                    "side_rank": rank,
                    "dist_to_intercept_m": round(
                        math.dist((a.pos_m.x, a.pos_m.y), (end_pos.x, end_pos.y)),
                        2,
                    ),
                    "v0_ms": a.vel_ms,
                    "trace": trace,
                    "missing_n": missing,
                    "spike_n": spikes,
                    "truncated": missing > 0,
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
        mr = label_match(m.strip())
        rows.extend(mr)
        print(f"{m.strip()}: {len(mr)} runs")
    trunc = sum(1 for r in rows if r["truncated"])
    spiked = sum(1 for r in rows if r["spike_n"] > 0)
    print(
        f"rows={len(rows)} truncated={trunc} ({trunc / len(rows):.3f}) spiked={spiked} ({spiked / len(rows):.3f})"
    )
    print(f"missing frames total={sum(r['missing_n'] for r in rows)}")
    print(f"spike frames total={sum(r['spike_n'] for r in rows)}")
    if args.bank:
        assert args.matches == ",".join(MATCHES), "bank only full 7-match runs"
        with open("data/pooled/idsse_presser_runs.pkl", "wb") as f:
            pickle.dump(rows, f)
        print(f"banked {len(rows)} rows -> data/pooled/idsse_presser_runs.pkl")


if __name__ == "__main__":
    main()
