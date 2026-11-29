"""Swap experiment: measured presser config vs base (slice 3).

Recomputes all 1,160 IDSSE margins under three configs (same call as
scripts/label_retention.py otherwise):
- BASE: shipped constants (burst 3.5, cap 8.5, floor 0.25).
- MEAS-A: max_accel = pooled median effective accel from
  idsse_presser_profile.pkl (cap/floor unchanged). The candidate.
- MEAS-B: A + reaction floor 0.25 -> 0.38 (turn-in median).
  Sensitivity only — turner median applied to all is an upper bound,
  not a candidate.

Patching is process-local (functools.partial on presser_arrival_s,
module attr for the floor); src/ untouched. Writes nothing.

A wins iff ALL hold (pre-registered):
1. pinned gradient shape preserved (d1->d4 monotone) with d1 within
   +/-0.03 of BASE;
2. t_press residual median vs the 0.5 m yardstick closer to 0 by > 0.05
   (margin and t_press residuals are identical — t_ball cancels);
3. viability flips (sign change vs BASE) < 2%.
Else RETAIN base, relabeled measured-supported. --bank writes
data/pooled/idsse_presser_swap_margins.pkl (per-config margins for the
CI-verifiable adjudication). Run:
  python3 scripts/swap_presser_config.py [--matches J03WPY]
"""

import argparse
import functools
import math
import pickle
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
from src.models.pressing import arrival as arrival_mod
from src.models.pressing.arrival import arrival_margin
from src.models.pressing.types import PressingActor

MATCHES = ["J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WQQ", "J03WR9", "J03WPY"]


def _comp(m: str) -> str:
    return "000001" if m in ("J03WMX", "J03WN1") else "000002"


def margins_match(m: str):
    c = _comp(m)
    base = "/tmp/idsse_raw/DFL"
    mp = f"{base}_02_01_matchinformation_DFL-COM-{c}_DFL-MAT-{m}.xml"
    pp = f"{base}_04_03_positions_raw_observed_DFL-COM-{c}_DFL-MAT-{m}.xml"
    ep = f"{base}_03_02_events_raw_DFL-COM-{c}_DFL-MAT-{m}.xml"
    length, width, teams, names = _load_roster(mp)
    frames, ball, stamps = _read_tracking(pp, teams, length, width)
    passes = _read_passes(ep, stamps, teams, names)
    out = []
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
        res = arrival_margin(
            rec,
            opps,
            p.passer_pos_m,
            live_pressers=True,
            measured=(end_pos, (end_frame - p.start_frame) / FRAME_HZ),
        )
        out.append((m, p.start_frame, p.complete, res.margin_s, res.t_press_s))
    return out


def decile_shape(rows):
    """Pinned shape: d1->d4 monotone falling (d5/d6 bump allowed)."""
    s = sorted(rows, key=lambda r: r[3])
    n = len(s)
    rates = []
    for d in range(10):
        seg = s[d * n // 10 : (d + 1) * n // 10]
        fails = sum(1 for r in seg if not r[2])
        rates.append(fails / len(seg) if seg else float("nan"))
    mono4 = all(rates[i] >= rates[i + 1] for i in range(3))
    return rates[0], mono4, rates


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", default=",".join(MATCHES))
    ap.add_argument("--bank", action="store_true")
    args = ap.parse_args()
    prof = pickle.load(open("data/pooled/idsse_presser_profile.pkl", "rb"))
    acc_med = round(statistics.median(p["a_eff_ms2"] for p in prof), 2)
    audit = pickle.load(open("data/pooled/idsse_presser_arrival_audit.pkl", "rb"))
    obs05 = {(r["match"], r["start_frame"]): r["obs_05m_s"] for r in audit}
    print(f"measured accel median={acc_med}")

    orig_arrival = arrival_mod.presser_arrival_s
    orig_floor = arrival_mod.HUMAN_REACTION_FLOOR_S
    cfgs = {}
    try:
        cfgs["BASE"] = margins_all(args)
        arrival_mod.presser_arrival_s = functools.partial(
            orig_arrival, max_accel_mss=acc_med
        )
        cfgs["MEAS-A"] = margins_all(args)
        arrival_mod.HUMAN_REACTION_FLOOR_S = 0.38
        cfgs["MEAS-B"] = margins_all(args)
    finally:
        arrival_mod.presser_arrival_s = orig_arrival
        arrival_mod.HUMAN_REACTION_FLOOR_S = orig_floor

    for name, rows in cfgs.items():
        d1, mono4, vec = decile_shape(rows)
        print(
            f"{name}: d1={d1:.3f} d1-d4-monotone={mono4} vec={[round(v, 3) for v in vec]}"
        )
    for name, rows in cfgs.items():
        # Residual on the t_press basis: margin and t_press residuals are
        # identical (t_ball cancels), but margin - obs mixes clocks.
        sub = [
            tp - obs05[(m, f)]
            for m, f, c, mg, tp in rows
            if obs05.get((m, f)) is not None
        ]
        print(f"{name}: n={len(sub)} residual-05m median={statistics.median(sub):.3f}")
    for name in ("MEAS-A", "MEAS-B"):
        bmg = [mg for _, _, _, mg, tp in cfgs["BASE"]]
        nmg = [mg for _, _, _, mg, tp in cfgs[name]]
        flips = sum(1 for b, n in zip(bmg, nmg) if (b > 0) != (n > 0))
        rho = _spearman(bmg, nmg)
        print(
            f"{name} vs BASE: flips={flips} ({flips / len(bmg):.3f}) spearman={rho:.4f}"
        )
    if args.bank:
        assert args.matches == ",".join(MATCHES), "bank only full 7-match runs"
        with open("data/pooled/idsse_presser_swap_margins.pkl", "wb") as f:
            pickle.dump(
                {
                    k: [(m, s, c, mg, tp) for m, s, c, mg, tp in v]
                    for k, v in cfgs.items()
                },
                f,
            )
        print("banked per-config margins -> data/pooled/idsse_presser_swap_margins.pkl")


def margins_all(args):
    rows = []
    for m in args.matches.split(","):
        rows.extend(margins_match(m.strip()))
    return rows


def _spearman(xs, ys):
    rx = _rank(xs)
    ry = _rank(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    return cov / math.sqrt(vx * vy)


def _rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    for r, i in enumerate(order):
        ranks[i] = r + 1
    return ranks


if __name__ == "__main__":
    main()
