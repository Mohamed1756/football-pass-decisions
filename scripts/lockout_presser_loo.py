"""LOO lockout per defender (attribution Level 2).

For every banked reception, recompute the chosen-outlet margin with
each opponent removed in turn (live_pressers + measured, same call
as label_retention.py). loo_delta = margin_without_d - margin_full:
zero unless d binds (is the best presser). Self-check: full
recompute must equal the banked retention margin exactly.

Pre-registered bar: per-defender mean LOO deltas must spread wider
than the pooled null — permutation test shuffling defender labels
within match (500 shuffles, seed 20261130); survive iff p < 0.05.
(The IQR-vs-spread form is vacuous under 0-inflation and reported
only as context.) p >= 0.05: kill, attribution stays pooled.
Binding-rate spread reported alongside (same bar shape).

Writes data/pooled/idsse_presser_loo.pkl with --bank. Run:
  python3 scripts/lockout_presser_loo.py [--matches J03WPY] [--bank]
"""

import argparse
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


def _comp(m: str) -> str:
    return "000001" if m in ("J03WMX", "J03WN1") else "000002"


def lockout_match(m: str) -> tuple:
    c = _comp(m)
    base = "/tmp/idsse_raw/DFL"
    mp = f"{base}_02_01_matchinformation_DFL-COM-{c}_DFL-MAT-{m}.xml"
    pp = f"{base}_04_03_positions_raw_observed_DFL-COM-{c}_DFL-MAT-{m}.xml"
    ep = f"{base}_03_02_events_raw_DFL-COM-{c}_DFL-MAT-{m}.xml"
    length, width, teams, names = _load_roster(mp)
    frames, ball, stamps = _read_tracking(pp, teams, length, width)
    passes = _read_passes(ep, stamps, teams, names)
    rows = []
    checked = 0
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
        kw = dict(
            passer_pos=p.passer_pos_m,
            live_pressers=True,
            measured=(end_pos, (end_frame - p.start_frame) / FRAME_HZ),
        )
        full = arrival_margin(rec, opps, **kw)
        if full.best_presser_id is None:
            continue
        for op in opps:
            loo = arrival_margin(rec, [o for o in opps if o is not op], **kw)
            rows.append(
                {
                    "match": m,
                    "start_frame": p.start_frame,
                    "defender_pid": op.provider_id,
                    "binding": op.track_id == full.best_presser_id,
                    "margin_full": full.margin_s,
                    "loo_delta": round(loo.margin_s - full.margin_s, 3),
                }
            )
            checked += 1
    return rows, checked


def main() -> None:
    import pickle

    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", default=",".join(MATCHES))
    ap.add_argument("--bank", action="store_true")
    args = ap.parse_args()
    rows = []
    for m in args.matches.split(","):
        mr, n = lockout_match(m.strip())
        rows.extend(mr)
        print(f"{m.strip()}: {len(mr)} loo rows ({n} opp-calls)")
    ret = pickle.load(open("data/pooled/idsse_retention_labeled.pkl", "rb"))
    rm = {(r["match"], r["pass_idx"]): r["margin_s"] for r in ret}
    base = {}
    for r in rows:
        base.setdefault((r["match"], r["start_frame"]), r["margin_full"])
    bad = sum(1 for k, v in base.items() if abs(v - rm[k]) > 1e-9)
    print(f"recompute check vs banked margins: {bad} mismatches of {len(base)}")
    assert bad == 0, "recompute path diverged from banked margins"
    by = {}
    for r in rows:
        by.setdefault((r["match"], r["defender_pid"]), []).append(r)
    prof = []
    for (m, pid), vs in sorted(by.items()):
        ds = sorted(v["loo_delta"] for v in vs)
        q1, q3 = ds[len(ds) // 4], ds[3 * len(ds) // 4]
        bind = sum(1 for v in vs if v["binding"])
        prof.append(
            {
                "match": m,
                "defender_pid": pid,
                "n": len(vs),
                "bind_rate": round(bind / len(vs), 3),
                "loo_mean": round(statistics.fmean(ds), 3),
                "loo_iqr": round(q3 - q1, 3),
            }
        )
    elig = [p for p in prof if p["n"] >= 15]
    print(f"defenders={len(prof)} eligible={len(elig)}")
    if not elig:
        print("no eligible defenders: KILL")
    else:
        means = [p["loo_mean"] for p in elig]
        iqrs = [p["loo_iqr"] for p in elig]
        spread = max(means) - min(means)
        noise = statistics.median(iqrs)
        print(
            f"loo-mean range: {min(means):.3f}-{max(means):.3f} spread={spread:.3f} vs median IQR={noise:.3f}"
        )
        print(
            "NOTE: IQR bar is vacuous under 0-inflation (median IQR 0) — reported only;"
        )
        print("adjudication uses the permutation null below.")
        import random

        rng = random.Random(20261130)
        by_match = {}
        for r in rows:
            by_match.setdefault(r["match"], []).append(r)
        ge = 0
        B = 500
        for _ in range(B):
            pmeans = []
            for m, rs in by_match.items():
                pids = [r["defender_pid"] for r in rs]
                rng.shuffle(pids)
                agg = {}
                for r, pid in zip(rs, pids):
                    agg.setdefault(pid, []).append(r["loo_delta"])
                for pid, ds in agg.items():
                    if len(ds) >= 15:
                        pmeans.append(sum(ds) / len(ds))
            if pmeans and max(pmeans) - min(pmeans) >= spread:
                ge += 1
        pval = (1 + ge) / (1 + B)
        print(f"permutation null (500 shuffles, seed 20261130): p={pval:.3f}")
        print(
            "SURVIVE (lockout spreads)"
            if pval < 0.05 and spread > 0
            else "KILL (lockout pooled)"
        )
        br = [p["bind_rate"] for p in elig]
        print(f"bind-rate range: {min(br):.3f}-{max(br):.3f}")
    if args.bank:
        assert args.matches == ",".join(MATCHES), "bank only full 7-match runs"
        with open("data/pooled/idsse_presser_loo.pkl", "wb") as f:
            pickle.dump(rows, f)
        with open("data/pooled/idsse_presser_loo_defenders.pkl", "wb") as f:
            pickle.dump(prof, f)
        print(f"banked {len(rows)} loo rows, {len(prof)} defenders")


if __name__ == "__main__":
    main()
