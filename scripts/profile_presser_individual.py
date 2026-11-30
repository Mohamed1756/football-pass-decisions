"""Per-defender closing profiles + separation adjudication (attribution L1).

Aggregates the 2,320 banked runs by (match, presser_pid): median
sustained closing peak and effective accel per defender. Closing
recomputed from traces (same convention as fit_presser_profile.py:
central difference, 3-frame sustained peak).

Pre-registered bar: defenders with n >= 15 runs in a match; if
max-min of per-defender median closing peaks <= the median
within-defender IQR, individuals don't separate (theater) — kill,
pooled profile stands. Survive earns the Level-2 LOO lockout pass.

Writes data/pooled/idsse_presser_individual.pkl with --bank. Run:
  python3 scripts/profile_presser_individual.py [--bank]
"""

import argparse
import math
import pickle
import statistics
import sys

sys.path.insert(0, ".")

MIN_RUNS = 15
HZ = 25.0


def closing_trace(trace, ix, iy):
    d = [math.dist(p, (ix, iy)) for p in trace]
    return [-(d[t + 1] - d[t - 1]) / (2.0 / HZ) for t in range(1, len(d) - 1)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", action="store_true")
    args = ap.parse_args()
    runs = pickle.load(open("data/pooled/idsse_presser_runs.pkl", "rb"))
    ret = pickle.load(open("data/pooled/idsse_retention_labeled.pkl", "rb"))
    ice = {(r["match"], r["pass_idx"]): (r["recept_x_m"], r["recept_y_m"]) for r in ret}
    by = {}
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
        t_peak = sm.index(peak) + 2
        a_eff = (peak - c0) / (t_peak / HZ) if t_peak > 0 else None
        by.setdefault((r["match"], r["presser_pid"]), []).append((peak, a_eff))
    prof = []
    for (m, pid), vals in sorted(by.items()):
        peaks = sorted(v[0] for v in vals)
        accs = sorted(v[1] for v in vals if v[1] is not None)
        q1, q3 = peaks[len(peaks) // 4], peaks[3 * len(peaks) // 4]
        prof.append(
            {
                "match": m,
                "presser_pid": pid,
                "n": len(vals),
                "c_peak_med": round(statistics.median(peaks), 2),
                "c_peak_iqr": round(q3 - q1, 2),
                "a_eff_med": round(statistics.median(accs), 2) if accs else None,
            }
        )
    if args.bank:
        with open("data/pooled/idsse_presser_individual.pkl", "wb") as f:
            pickle.dump(prof, f)
        print(
            f"banked {len(prof)} defenders -> data/pooled/idsse_presser_individual.pkl"
        )
    elig = [p for p in prof if p["n"] >= MIN_RUNS]
    print(f"defenders={len(prof)} eligible(n>={MIN_RUNS})={len(elig)}")
    if not elig:
        print("no eligible defenders: KILL (theater)")
        return
    meds = [p["c_peak_med"] for p in elig]
    iqrs = [p["c_peak_iqr"] for p in elig]
    spread = max(meds) - min(meds)
    noise = statistics.median(iqrs)
    print(
        f"eligible medians range: {min(meds):.2f}-{max(meds):.2f} spread={spread:.2f} vs median IQR={noise:.2f}"
    )
    per_match = {}
    for m in sorted({p["match"] for p in elig}):
        sub = [p for p in elig if p["match"] == m]
        if len(sub) >= 2:
            mm = [p["c_peak_med"] for p in sub]
            per_match[m] = (round(max(mm) - min(mm), 2), len(sub))
    print(f"per-match (spread, n_def): {per_match}")
    print(
        "SURVIVE (individuals separate)"
        if spread > noise
        else "KILL (theater: pooled stands)"
    )


if __name__ == "__main__":
    main()
