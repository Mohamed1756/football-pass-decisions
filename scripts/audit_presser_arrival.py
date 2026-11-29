"""Audit predicted presser arrival against observed tracking (slice -1).

Baseline for the t_press measurement plan: for every banked IDSSE
reception, predicted t_press (current code, live_pressers + measured
flight — same call as scripts/label_retention.py; banked as pred_s)
vs observed time for the predicted presser to reach the intercept,
straight from tracking. Residual pred-obs is the t_press error, which
equals the margin error (t_ball cancels).

Pre-registered, no fitting:
- contest radius 2.0 m (same gate as the touch rule — one convention).
- observation window start+1 .. start+75 (3 s, STRUCT window).
- population: the model's own pick (best_presser_id). Residuals on
  closers; close rate + predicted split for non-closers.
- unscorable rows (no best presser) counted, never scored.
Writes data/pooled/idsse_presser_arrival_audit.pkl with --bank (one row
per reception: match/start_frame join keys, predicted + observed presser
arrival). Prints the table. Run:
  python3 scripts/audit_presser_arrival.py [--matches J03WPY] [--bank]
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
CONTEST_M = 2.0
WINDOW_FRAMES = 75  # 3 s at 25 Hz


def _comp(m: str) -> str:
    return "000001" if m in ("J03WMX", "J03WN1") else "000002"


def audit_match(m: str) -> list:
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
            rows.append({"closed": None})
            continue
        pid = tid_of[res.best_presser_id]
        obs = {2.0: None, 1.0: None, 0.5: None}
        for f in range(p.start_frame + 1, p.start_frame + WINDOW_FRAMES + 1):
            pos = frames.get(f, {}).get(pid)
            if pos is None:
                continue
            d = math.dist(pos, (end_pos.x, end_pos.y))
            for rad in obs:
                if obs[rad] is None and d <= rad:
                    obs[rad] = (f - p.start_frame) / FRAME_HZ
            if all(v is not None for v in obs.values()):
                break
        rows.append(
            {
                "match": m,
                "start_frame": p.start_frame,
                "complete": p.complete,
                "pred_s": res.t_press_s,
                "obs_s": obs[2.0],
                "obs_1m_s": obs[1.0],
                "obs_05m_s": obs[0.5],
                "closed": obs[2.0] is not None,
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
        rows.extend(audit_match(m.strip()))
    scored = [r for r in rows if r["closed"] is not None]
    unscored = len(rows) - len(scored)
    closed = [r for r in scored if r["closed"]]
    open_ = [r for r in scored if not r["closed"]]
    print(
        f"rows={len(rows)} unscorable={unscored} closed={len(closed)} open={len(open_)}"
    )
    print(f"close rate={len(closed) / len(scored):.3f}")
    if closed:
        resid = [r["pred_s"] - r["obs_s"] for r in closed]
        print(
            f"residual pred-obs: median={statistics.median(resid):.3f} "
            f"mean={statistics.fmean(resid):.3f} "
            f"q25={sorted(resid)[len(resid) // 4]:.3f} "
            f"q75={sorted(resid)[3 * len(resid) // 4]:.3f}"
        )
        print(
            f"pred t_press median closed={statistics.median([r['pred_s'] for r in closed]):.3f}"
        )
    for key in ("obs_1m_s", "obs_05m_s"):
        sub = [r for r in scored if r[key] is not None]
        rr = [r["pred_s"] - r[key] for r in sub]
        print(f"{key}: n={len(sub)} residual median={statistics.median(rr):.3f}")
    if open_:
        print(
            f"pred t_press median open={statistics.median([r['pred_s'] for r in open_]):.3f}"
        )
    if args.bank:
        assert args.matches == ",".join(MATCHES), "bank only full 7-match runs"
        with open("data/pooled/idsse_presser_arrival_audit.pkl", "wb") as f:
            pickle.dump(rows, f)
        print(f"banked {len(rows)} rows -> data/pooled/idsse_presser_arrival_audit.pkl")


if __name__ == "__main__":
    main()
