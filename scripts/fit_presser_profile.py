"""Fit the presser sprint profile on banked runs (slice 1).

Reads banked pools only (no raw). For each run, closing speed toward
the intercept (joined from the retention pool's recept_x/y):
central-difference on the trace, c0 from the banked loader velocity
projected onto the start heading, peak as 3-frame sustained max.

Pre-registered falsifier (assumed form: burst 3.5 m/s^2 to 8.5 m/s cap):
- median sustained peak closing speed within +/-1 m/s of 8.5, and
- median effective accel (peak - c0)/t_peak within [2.5, 4.5],
each required overall AND on all 7 per-match medians (clustered
intervals lie ~4x narrow; the assumption must survive every match).
Survive -> measured values banked with derivation. Reject -> assumed
form deleted at slice 3, replacement = measured medians below.

Pre-registered rules:
- stratum: speed0 <= 1.0 m/s standstill, else moving (separate curves).
- t_peak == 0 (already at max, decelerating in): excluded from the
  accel fit, counted and disclosed.
- cap observed iff p95 sustained peak >= 7.5; below that the 1 s
  short-pass window cannot see the cap and 8.5 stays assumed.

Writes data/pooled/idsse_presser_profile.pkl with --bank (one row per
run: closing measurements + stratum). Run:
  python3 scripts/fit_presser_profile.py [--bank]
"""

import math
import pickle
import statistics
import sys

sys.path.insert(0, ".")

ACCEL_LO, ACCEL_HI = 2.5, 4.5
CAP_CENTER, CAP_TOL = 8.5, 1.0
STILL_MS = 1.0
CAP_OBSERVED_P95 = 7.5
HZ = 25.0


def closing_trace(trace, ix, iy):
    """Central-difference closing speed toward (ix, iy), m/s."""
    d = [math.dist(p, (ix, iy)) for p in trace]
    return [-(d[t + 1] - d[t - 1]) / (2.0 / HZ) for t in range(1, len(d) - 1)]


def main() -> None:
    bank = "--bank" in sys.argv
    runs = pickle.load(open("data/pooled/idsse_presser_runs.pkl", "rb"))
    ret = pickle.load(open("data/pooled/idsse_retention_labeled.pkl", "rb"))
    ice = {(r["match"], r["pass_idx"]): (r["recept_x_m"], r["recept_y_m"]) for r in ret}
    prof = []
    for r in runs:
        ix, iy = ice[(r["match"], r["start_frame"])]
        p0 = r["trace"][0]
        ux, uy = ix - p0[0], iy - p0[1]
        n = math.hypot(ux, uy) or 1.0
        v0x, v0y = r["v0_ms"]
        c0 = (v0x * ux + v0y * uy) / n
        cs = closing_trace(r["trace"], ix, iy)
        sm = [(cs[t - 1] + cs[t] + cs[t + 1]) / 3.0 for t in range(1, len(cs) - 1)]
        peak = max(sm)
        t_peak = sm.index(peak) + 2  # offset: sm[0] centers trace frame 2
        speed0 = math.hypot(v0x, v0y)
        stratum = "still" if speed0 <= STILL_MS else "moving"
        a_eff = (peak - c0) / (t_peak / HZ) if t_peak > 0 else None
        prof.append(
            {
                "match": r["match"],
                "start_frame": r["start_frame"],
                "side_rank": r["side_rank"],
                "complete": r["complete"],
                "stratum": stratum,
                "c0_ms": round(c0, 2),
                "c_peak_ms": round(peak, 2),
                "t_peak_s": round(t_peak / HZ, 2),
                "a_eff_ms2": round(a_eff, 2) if a_eff is not None else None,
            }
        )
    if bank:
        with open("data/pooled/idsse_presser_profile.pkl", "wb") as f:
            pickle.dump(prof, f)
        print(f"banked {len(prof)} rows -> data/pooled/idsse_presser_profile.pkl")

    for stratum in ("still", "moving"):
        sub = [p for p in prof if p["stratum"] == stratum]
        acc = [p["a_eff_ms2"] for p in sub if p["a_eff_ms2"] is not None]
        print(f"--- {stratum}: n={len(sub)} accel-fit n={len(acc)}")
        if not acc:
            continue
        print(f"  c_peak median={statistics.median([p['c_peak_ms'] for p in sub]):.2f}")
        print(f"  a_eff median={statistics.median(acc):.2f}")
        print(f"  t_peak median={statistics.median([p['t_peak_s'] for p in sub]):.2f}s")
        per_match_acc = {}
        per_match_peak = {}
        for m in sorted({p["match"] for p in sub}):
            sm_acc = [
                p["a_eff_ms2"]
                for p in sub
                if p["match"] == m and p["a_eff_ms2"] is not None
            ]
            sm_peak = [p["c_peak_ms"] for p in sub if p["match"] == m]
            per_match_acc[m] = statistics.median(sm_acc) if sm_acc else None
            per_match_peak[m] = statistics.median(sm_peak)
        print(f"  per-match a_eff medians: {per_match_acc}")
        print(f"  per-match c_peak medians: {per_match_peak}")
    peaks = sorted(p["c_peak_ms"] for p in prof)
    print(
        f"p95 sustained peak={peaks[int(len(peaks) * 0.95)]:.2f} (cap observed iff >= {CAP_OBSERVED_P95})"
    )
    print(f"t_peak==0 excluded: {sum(1 for p in prof if p['t_peak_s'] == 0.0)}")
    print(f"c0<0 (moving away at start): {sum(1 for p in prof if p['c0_ms'] < 0)}")


if __name__ == "__main__":
    main()
