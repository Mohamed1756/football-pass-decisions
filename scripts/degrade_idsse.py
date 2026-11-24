"""Degrade IDSSE optical tracking to broadcast-like noise, rescore, compare.

Reproduce-then-extend on raw: the 7 matches at /tmp/idsse_raw (HuggingFace
`pysport/idsse-data`, re-downloadable). Conditioning frozen on clean
(same reception rule as scripts/label_choice_sets.py); only values degrade.

Operators (sweep, never one tuned sigma):
- time: 25 Hz event/reception frames quantized to the nearest 10 Hz grid
  (index-space map, offset-safe; dt from stamps, never assumed 0.1 s).
- space: iid Gaussian jitter sigma in {0.0, 0.2, 0.5, 1.0} m on every
  position entering the margin (freeze actors, velocity neighbours,
  reception intercept). 0.0 = downsample-only control.
- velocities: clean via idsse._velocity (25 Hz central difference);
  degraded via central difference on jittered 10 Hz neighbours
  (idx +/- 2, dt from stamps). Gating stays inside arrival_margin.

Paths:
- frozen: full choice sets, all outlets, no velocities (calibration
  convention). Rank stability lives here.
- live+measured: chosen outlet only, gated velocities + observed
  (intercept, t_ball). Margin stability lives here.

Pass bar (pre-registered): at sigma=0.5 m + 10 Hz, rank-0 agreement
>=0.85, top-2 >=0.90, 90% of margins within +/-1 frozen decile,
pooled-decile monotone d1->d10 preserved, frozen-edge d1 rate within
0.03 of clean. Fail = instrument does not survive broadcast.

Writes nothing to data/pooled. Prints the table. Run:
  python3 scripts/degrade_idsse.py [--matches J03WPY] [--sigma 0.5]
"""

import argparse
import sys

sys.path.insert(0, ".")

import numpy as np

from src.core.geometry import PitchPoint
from src.io.idsse import (
    _load_roster,
    _read_passes,
    _read_tracking,
    _reception_point,
    _velocity,
)
from src.models.pressing.arrival import arrival_margin
from src.models.pressing.calibration import margin_decile, rank_outlets
from src.models.pressing.types import PressingActor

MATCHES = ["J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WQQ", "J03WR9", "J03WPY"]
SIGMAS = (0.0, 0.2, 0.5, 1.0)
SEED = 20261124


def _comp(m: str) -> str:
    return "000001" if m in ("J03WMX", "J03WN1") else "000002"


def _quantize(idx: int, n: int) -> int:
    """25 Hz index -> nearest 10 Hz grid index -> back. Offset-safe."""
    return int(round(round(idx * 10.0 / 25.0) * 25.0 / 10.0, 0))


def _jit(rng: np.random.Generator, pos: tuple, s: float) -> tuple:
    if s <= 0.0:
        return pos
    return (pos[0] + float(rng.normal(0.0, s)), pos[1] + float(rng.normal(0.0, s)))


def _vel_10hz(
    frames,
    stamps,
    ordered,
    index_of,
    f0: int,
    pid: str,
    rng: np.random.Generator,
    s: float,
) -> tuple:
    i = index_of.get(f0)
    if i is None:
        return (0.0, 0.0)
    n = len(ordered)
    i1 = min(max(_quantize(i, n) - 2, 0), n - 1)
    i2 = min(max(_quantize(i, n) + 2, 0), n - 1)
    f1, f2 = ordered[i1], ordered[i2]
    p1 = frames.get(f1, {}).get(pid)
    p2 = frames.get(f2, {}).get(pid)
    if p1 is None or p2 is None or f1 == f2:
        return (0.0, 0.0)
    q1 = _jit(rng, p1, s)
    q2 = _jit(rng, p2, s)
    dt = stamps[f2] - stamps[f1]
    if dt <= 1e-6:
        return (0.0, 0.0)
    return (round((q2[0] - q1[0]) / dt, 2), round((q2[1] - q1[1]) / dt, 2))


def run_match(m: str, mi: int, sigmas: tuple) -> dict:
    c = _comp(m)
    base = "/tmp/idsse_raw/DFL"
    mp = f"{base}_02_01_matchinformation_DFL-COM-{c}_DFL-MAT-{m}.xml"
    pp = f"{base}_04_03_positions_raw_observed_DFL-COM-{c}_DFL-MAT-{m}.xml"
    ep = f"{base}_03_02_events_raw_DFL-COM-{c}_DFL-MAT-{m}.xml"
    length, width, teams, names = _load_roster(mp)
    frames, ball, stamps = _read_tracking(pp, teams, length, width)
    passes = _read_passes(ep, stamps, teams, names)
    ordered = sorted(frames)
    index_of = {f: i for i, f in enumerate(ordered)}
    rev: dict = {}
    for pid, nm in names.items():
        rev.setdefault((nm, teams.get(pid)), []).append(pid)

    acc: dict = {
        s: {
            "sets": 0,
            "rank0": 0,
            "top2": 0,
            "mae": 0.0,
            "n_m": 0,
            "dec_exact": 0,
            "dec_w1": 0,
            "n_d": 0,
            "unsc": 0,
            "live_mae": 0.0,
            "live_n": 0,
            "live_unsc": 0,
            "rows": [],
        }
        for s in sigmas
    }
    clean_rows: list = []
    n_clean_unsc = 0
    n_sets = 0
    for p in passes:
        found = _reception_point(ball, frames, p.start_frame, p.target_id)
        if found is None:
            continue
        _, end_frame = found
        f0 = p.start_frame
        frame = frames.get(f0)
        b0 = ball.get(f0)
        if not frame or b0 is None:
            continue
        side = teams.get(p.target_id)
        mates = {pid: pos for pid, pos in frame.items() if teams.get(pid) == side}
        opps = {pid: pos for pid, pos in frame.items() if teams.get(pid) != side}
        if not mates or not opps or p.target_id not in mates:
            continue
        cands = rev.get((p.passer, p.passer_team), [])
        if len(cands) == 1 and cands[0] in mates and cands[0] != p.target_id:
            mates.pop(cands[0])
        else:
            others = [pid for pid in mates if pid != p.target_id]
            if not others:
                continue
            nearest = min(
                others,
                key=lambda pid: (mates[pid][0] - b0[0]) ** 2
                + (mates[pid][1] - b0[1]) ** 2,
            )
            mates.pop(nearest, None)
        if p.target_id not in mates or not mates:
            continue
        passer_pos = PitchPoint(*b0)
        outlet_pids = sorted(mates)
        opp_actors = [
            PressingActor(
                track_id=tid, team_id="opp", pos_m=PitchPoint(*pos), provider_id=pid
            )
            for tid, (pid, pos) in enumerate(sorted(opps.items()))
        ]
        clean_margins = []
        for tid, pid in enumerate(outlet_pids):
            res = arrival_margin(
                PressingActor(
                    track_id=tid,
                    team_id=side or "unknown",
                    pos_m=PitchPoint(*mates[pid]),
                    provider_id=pid,
                ),
                opp_actors,
                passer_pos,
            )
            clean_margins.append(res.margin_s)
        n_sets += 1
        if all(v <= -99.0 for v in clean_margins):
            n_clean_unsc += 1
            continue
        clean_ranks = rank_outlets(clean_margins)
        clean_top2 = {outlet_pids[i] for i, r in enumerate(clean_ranks) if r.rank < 2}
        clean_r0 = outlet_pids[
            next(i for i, r in enumerate(clean_ranks) if r.rank == 0)
        ]
        t_ball_clean = (end_frame - f0) / 25.0
        recept = ball.get(end_frame)

        i0 = index_of.get(f0, 0)
        f0b = ordered[min(max(_quantize(i0, len(ordered)), 0), len(ordered) - 1)]
        frame_b = frames.get(f0b, frame)
        ie = index_of.get(end_frame, i0)
        eq = ordered[min(max(_quantize(ie, len(ordered)), 0), len(ordered) - 1)]
        t_ball_deg = (
            stamps[eq] - stamps[f0b] if eq in stamps and f0b in stamps else t_ball_clean
        )
        tid_c = outlet_pids.index(p.target_id)
        if clean_margins[tid_c] > -99.0:
            clean_rows.append((clean_margins[tid_c], p.complete))
        for s in sigmas:
            rng = np.random.default_rng(SEED + mi * 1000 + (f0 % 997))
            mates_d = {}
            for pid in outlet_pids:
                pos = frame_b.get(pid, mates[pid])
                mates_d[pid] = _jit(rng, pos, s)
            opps_d = {}
            for pid in sorted(opps):
                pos = frame_b.get(pid, opps[pid])
                opps_d[pid] = _jit(rng, pos, s)
            opp_d = [
                PressingActor(
                    track_id=tid, team_id="opp", pos_m=PitchPoint(*pos), provider_id=pid
                )
                for tid, (pid, pos) in enumerate(sorted(opps_d.items()))
            ]
            deg_margins = []
            for tid, pid in enumerate(outlet_pids):
                res = arrival_margin(
                    PressingActor(
                        track_id=tid,
                        team_id=side or "unknown",
                        pos_m=PitchPoint(*mates_d[pid]),
                        provider_id=pid,
                    ),
                    opp_d,
                    passer_pos,
                )
                deg_margins.append(res.margin_s)
            a = acc[s]
            a["sets"] += 1
            deg_ranks = rank_outlets(deg_margins)
            deg_r0 = outlet_pids[
                next(i for i, r in enumerate(deg_ranks) if r.rank == 0)
            ]
            if deg_r0 == clean_r0:
                a["rank0"] += 1
            deg_top2 = {outlet_pids[i] for i, r in enumerate(deg_ranks) if r.rank < 2}
            if deg_top2 == clean_top2:
                a["top2"] += 1
            for cm, dm in zip(clean_margins, deg_margins):
                if cm <= -99.0 or dm <= -99.0:
                    continue
                a["mae"] += abs(cm - dm)
                a["n_m"] += 1
                dc, dd = margin_decile(cm), margin_decile(dm)
                if dc == dd:
                    a["dec_exact"] += 1
                if abs(dc - dd) <= 1:
                    a["dec_w1"] += 1
                a["n_d"] += 1
            if all(v <= -99.0 for v in deg_margins):
                a["unsc"] += 1
            if deg_margins[tid_c] > -99.0:
                a["rows"].append((deg_margins[tid_c], p.complete))
            # live+measured on the chosen outlet only
            tid_c = outlet_pids.index(p.target_id)
            rec_vel = _velocity(frames, f0, p.target_id)
            res_c = arrival_margin(
                PressingActor(
                    track_id=tid_c,
                    team_id=side or "unknown",
                    pos_m=PitchPoint(*mates[p.target_id]),
                    vel_ms=rec_vel,
                    provider_id=p.target_id,
                ),
                [
                    PressingActor(
                        track_id=t.track_id,
                        team_id="opp",
                        pos_m=t.pos_m,
                        vel_ms=_velocity(frames, f0, t.provider_id),
                        provider_id=t.provider_id,
                    )
                    for t in opp_actors
                ],
                passer_pos,
                live_pressers=True,
                measured=(PitchPoint(*recept), t_ball_clean) if recept else None,
            )
            if res_c.margin_s <= -99.0 or recept is None:
                continue
            rv = _vel_10hz(frames, stamps, ordered, index_of, f0, p.target_id, rng, s)
            opps_live = []
            for t in opp_actors:
                opps_live.append(
                    PressingActor(
                        track_id=t.track_id,
                        team_id="opp",
                        pos_m=PitchPoint(*opps_d[t.provider_id]),
                        vel_ms=_vel_10hz(
                            frames, stamps, ordered, index_of, f0, t.provider_id, rng, s
                        ),
                        provider_id=t.provider_id,
                    )
                )
            intercept_d = PitchPoint(*_jit(rng, recept, s))
            res_d = arrival_margin(
                PressingActor(
                    track_id=tid_c,
                    team_id=side or "unknown",
                    pos_m=PitchPoint(*mates_d[p.target_id]),
                    vel_ms=rv,
                    provider_id=p.target_id,
                ),
                opps_live,
                passer_pos,
                live_pressers=True,
                measured=(intercept_d, t_ball_deg),
            )
            if res_d.margin_s <= -99.0:
                a["live_unsc"] += 1
                continue
            a["live_mae"] += abs(res_c.margin_s - res_d.margin_s)
            a["live_n"] += 1
    return {
        "match": m,
        "sets": n_sets,
        "clean_unsc": n_clean_unsc,
        "acc": acc,
        "clean_rows": clean_rows,
    }


def _gradient(rows: list) -> tuple:
    """Frozen-edge incompletion per decile + monotone flag. Skips -99."""
    import collections

    bins: dict = collections.defaultdict(lambda: [0, 0])
    for marg, complete in rows:
        if marg <= -99.0:
            continue
        d = margin_decile(marg)
        bins[d][0] += not complete
        bins[d][1] += 1
    rates = [bins[d][0] / max(bins[d][1], 1) for d in range(1, 11)]
    ns = [bins[d][1] for d in range(1, 11)]
    mono = all(rates[d] >= rates[d + 1] for d in range(9))
    return rates, ns, mono


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matches", nargs="*", default=MATCHES)
    ap.add_argument("--sigma", nargs="*", type=float, default=list(SIGMAS))
    args = ap.parse_args()
    sigmas = tuple(args.sigma)
    tot = {
        s: {
            "sets": 0,
            "rank0": 0,
            "top2": 0,
            "mae": 0.0,
            "n_m": 0,
            "dec_exact": 0,
            "dec_w1": 0,
            "n_d": 0,
            "unsc": 0,
            "live_mae": 0.0,
            "live_n": 0,
            "live_unsc": 0,
            "rows": [],
        }
        for s in sigmas
    }
    clean_all: list = []
    for mi, m in enumerate(args.matches):
        r = run_match(m, MATCHES.index(m), sigmas)
        print(f"{m}: {r['sets']} sets ({r['clean_unsc']} clean-unscorable)")
        clean_all.extend(r["clean_rows"])
        for s in sigmas:
            for k in (
                "sets",
                "rank0",
                "top2",
                "mae",
                "n_m",
                "dec_exact",
                "dec_w1",
                "n_d",
                "unsc",
                "live_mae",
                "live_n",
                "live_unsc",
            ):
                tot[s][k] += r["acc"][s][k]
            tot[s]["rows"].extend(r["acc"][s]["rows"])
    print(
        "\nsigma | sets rank0 top2 | margMAE decExact decW1 | unsc+ | liveMAE liveN liveUnsc"
    )
    for s in sigmas:
        a = tot[s]
        sets = max(a["sets"], 1)
        print(
            f"{s:4.1f} | {a['sets']:4d} "
            f"{a['rank0'] / sets:.3f} {a['top2'] / sets:.3f} | "
            f"{a['mae'] / max(a['n_m'], 1):.3f} "
            f"{a['dec_exact'] / max(a['n_d'], 1):.3f} {a['dec_w1'] / max(a['n_d'], 1):.3f} | "
            f"{a['unsc']:4d} | "
            f"{a['live_mae'] / max(a['live_n'], 1):.3f} {a['live_n']:4d} {a['live_unsc']:4d}"
        )
    print("\nfrozen-edge chosen-outlet gradient (fail rate per decile):")
    rates_c, _, mono_c = _gradient(clean_all)
    print(
        "clean | "
        + " ".join(f"d{d}:{r:.3f}" for d, r in enumerate(rates_c, 1))
        + f" mono={mono_c} n={len(clean_all)}"
    )
    for s in sigmas:
        rates, _, mono = _gradient(tot[s]["rows"])
        print(
            f"{s:4.1f} | "
            + " ".join(f"d{d}:{r:.3f}" for d, r in enumerate(rates, 1))
            + f" mono={mono} d1drift={rates[0] - rates_c[0]:+.3f} n={len(tot[s]['rows'])}"
        )


if __name__ == "__main__":
    main()
