"""Passer traits on broadcast choice sets: who beats uniform, and does it pay?

Pre-registered verdict (fixed before running): a passer trait exists
iff (i) the count of n>=20 passers whose Wilson 95% CI lies strictly
above uniform exceeds the binomial 95th percentile under the null,
AND (ii) the rank-0-rate vs completion Pearson correlation's 95% CI
(Fisher z) excludes 0. Else the IDSSE null stands on broadcast too.

Uniform is exact here, not estimated: every banked set has 10 outlets
(verify_ok not needed — the target is provider ground truth).
Fallback rows (ambiguous identity) never enter traits. Attempt-only
pool: any trait conditions on attempting, as everywhere in this project.

Run: python3 scripts/choice_traits.py
"""

import collections
import math
import pickle
import statistics
import sys

sys.path.insert(0, ".")

POOL_PATH = "data/pooled/skillcorner_choice_sets_labeled.pkl"
MIN_N = 20


def wilson(fails: int, n: int) -> tuple:
    den = 1.0 + 1.96 * 1.96 / n
    c = fails / n + 1.96 * 1.96 / (2 * n)
    h = 1.96 * math.sqrt(fails / n * (1 - fails / n) / n + 1.96 * 1.96 / (4 * n * n))
    return max(0.0, (c - h) / den), min(1.0, (c + h) / den)


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for Bin(n, p), exact sum."""
    from math import comb

    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))


def pearson_ci(xs: list, ys: list) -> tuple:
    n = len(xs)
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return (0.0, 0.0, 0.0)
    r = sxy / math.sqrt(sxx * syy)
    r = min(0.999999, max(-0.999999, r))
    z = 0.5 * math.log((1 + r) / (1 - r))
    se = 1.0 / math.sqrt(n - 3)
    lo, hi = z - 1.96 * se, z + 1.96 * se

    def back(t: float) -> float:
        return (math.exp(2 * t) - 1) / (math.exp(2 * t) + 1)

    return (r, back(lo), back(hi))


def role_line(table: list) -> str:
    """Role concentration among above-uniform passers (diagnostic, not verdict)."""
    import glob
    import json
    import os

    roles: dict = {}
    for mp in glob.glob(os.path.join("/tmp/sk_raw/*/*_match.json")):
        try:
            with open(mp) as f:
                m = json.load(f)
        except (OSError, ValueError):
            continue
        for p in m.get("players", []):
            nm = p.get("short_name") or p.get("name", "")
            role = (p.get("player_role") or {}).get("name", "?")
            roles.setdefault(nm, collections.Counter())[role] += 1
    if not roles:
        return "roles: unavailable (no raw rosters)"

    def top(name: str) -> str:
        return roles.get(name, collections.Counter({"?": 1})).most_common(1)[0][0]

    beat = collections.Counter(top(r[0]) for r in table if r[8])
    rest = collections.Counter(top(r[0]) for r in table if not r[8])
    return f"roles above-uniform {dict(beat)} vs rest {dict(rest)}"


def main() -> None:
    rows = pickle.load(open(POOL_PATH, "rb"))
    by_passer: dict = collections.defaultdict(list)
    dropped = 0
    for r in rows:
        if r["passer_fallback"] or r["passer_id"] is None:
            dropped += 1
            continue
        by_passer[(r["passer"], r["passer_team"])].append(r)
    names: dict = collections.defaultdict(set)
    for name, team in by_passer:
        names[name].add(team)
    collisions = {n: t for n, t in names.items() if len(t) > 1}
    print(
        f"passers: {len(by_passer)} (dropped fallback: {dropped}; cross-team name collisions: {len(collisions)})"
    )
    for n, t in sorted(collisions.items()):
        print(f"  collision: {n} in {sorted(t)}")
    qual = {k: v for k, v in by_passer.items() if len(v) >= MIN_N}
    print(f"qualifying (n>={MIN_N}): {len(qual)} of {len(by_passer)}")
    above = 0
    rates, comps = [], []
    table = []
    for (name, team), rs in sorted(qual.items()):
        n = len(rs)
        k = sum(1 for r in rs if r["chosen_rank"] == 0)
        uni = sum(1.0 / r["n_outlets"] for r in rs) / n
        lo, hi = wilson(k, n)
        comp = sum(1 for r in rs if r["complete"]) / n
        beats = lo > uni
        above += beats
        rates.append(k / n)
        comps.append(comp)
        table.append((name, team, n, k / n, lo, hi, uni, comp, beats))
    for row in sorted(table, key=lambda r: r[3], reverse=True):
        name, team, n, r0, lo, hi, uni, comp, beats = row
        print(
            f"{' ' if beats else ' '}{name:18s} {team:16s} n={n:3d} rank0={r0:.3f} [{lo:.3f},{hi:.3f}] uni={uni:.3f} comp={comp:.3f}"
        )
    nq = len(qual)
    pval = binom_sf(above, nq, 0.025) if nq else 1.0
    print(f"above-uniform: {above}/{nq} (null Bin({nq},0.025) P>=k = {pval:.4f})")
    print(role_line(table))
    r, lo, hi = pearson_ci(rates, comps)
    print(f"rank0-vs-completion r={r:.3f} [{lo:.3f},{hi:.3f}] n={nq}")
    trait = pval < 0.05 and lo > 0.0
    print(
        "verdict: TRAIT"
        if trait
        else "verdict: null stands (IDSSE null holds on broadcast)"
    )


if __name__ == "__main__":
    main()
