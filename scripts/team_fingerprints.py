"""Team fingerprints with uncertainty, broadcast tracking (banked pool).

Per-team: n, base incompletion (Wilson 95% CI), median attempted margin
(bootstrap 95% CI), own-tightest-quintile fail (Wilson 95% CI),
pooled-Q1 fail for the absolute-tightness comparison. All resampling is
match-clustered with replacement (B=2000, seeded): matches, not rows,
are the independent units — within-match correlation is why the CIs
are wide on thin teams.

Tight-quintile definition (within-team own tightest 20%) reproduces the
published rates exactly (Perth 0.318, Western Utd 0.302, City 0.140);
pooled-Q1 (same absolute band for all) is shown alongside because it
answers the fairer comparison. Passim: Auckland 0.42 / Brisbane 0.83
median margins reproduce too.

Run: python3 scripts/team_fingerprints.py
"""

import collections
import json
import math
import pickle
import random
import statistics
import sys

sys.path.insert(0, ".")

B = 2000
SEED = 20261127
Z = 1.96


def wilson(fails: int, n: int) -> tuple:
    """Wilson 95% interval for a rate. Empty input -> (nan, nan)."""
    if n <= 0:
        return (float("nan"), float("nan"))
    p = fails / n
    den = 1 + Z * Z / n
    c = p + Z * Z / (2 * n)
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n))
    return (max(0.0, (c - h) / den), min(1.0, (c + h) / den))


def cluster_boot(by_match: dict, seed: int, stat) -> tuple:
    """Percentile bootstrap over matches (clustered resample)."""
    keys = sorted(by_match)
    if not keys:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    dist = []
    for _ in range(B):
        chosen = [keys[rng.randrange(len(keys))] for _ in range(len(keys))]
        pool = [r for k in chosen for r in by_match[k]]
        dist.append(stat(pool))
    dist.sort()
    return (dist[int(0.025 * B)], dist[int(0.975 * B)])


def base_fail(rows: list) -> float:
    return sum(o for _, o in rows) / len(rows)


def med_margin(rows: list) -> float:
    return statistics.median(m for m, _ in rows)


def tight_share(rows: list, frac: float = 0.2) -> float:
    ordered = sorted(rows)
    k = max(1, int(len(ordered) * frac))
    return sum(o for _, o in ordered[:k]) / k


def main() -> None:
    fp = pickle.load(open("data/pooled/skillcorner_team_margins.pkl", "rb"))
    meta = json.load(open("data/pooled/match_teams.json"))
    league = json.load(open("data/pooled/league_table.json"))["teams"]
    teams: dict = collections.defaultdict(list)
    by_match: dict = collections.defaultdict(lambda: collections.defaultdict(list))
    for (mid, side), rows in fp.items():
        t = meta[mid][side]
        teams[t].extend(rows)
        by_match[t][mid].extend(rows)
    allm = sorted(m for v in teams.values() for m, _ in v)
    q1 = allm[len(allm) // 5]
    print(f"{len(teams)} teams, pooled Q1 cutoff {q1:.2f}s")
    print(
        "team | n (matches) | base [95CI] | med cushion [95CI] | own-tightQ fail [95CI] | pooled-Q1 fail [95CI] | pos"
    )
    for i, t in enumerate(sorted(teams, key=lambda x: base_fail(teams[x]))):
        v = teams[t]
        n = len(v)
        nm = len(by_match[t])
        star = "*" if nm < 2 else " "
        b = base_fail(v)
        bw = wilson(sum(o for _, o in v), n)
        med = med_margin(v)
        medci = cluster_boot(by_match[t], 1000 + i, med_margin)
        own = tight_share(v)
        ownci = wilson(sum(o for m, o in sorted(v)[: max(1, n // 5)]), max(1, n // 5))
        pq = [o for m, o in v if m <= q1]
        pqci = wilson(sum(pq), len(pq))
        pos = league.get(t, {}).get("position")
        print(
            f"{t:16s} {n:5d} ({nm}){star} {b:.3f} [{bw[0]:.3f},{bw[1]:.3f}] "
            f"{med:+.2f} [{medci[0]:+.2f},{medci[1]:+.2f}] "
            f"{own:.3f} [{ownci[0]:.3f},{ownci[1]:.3f}] "
            f"{sum(pq) / max(len(pq), 1):.3f} [{pqci[0]:.3f},{pqci[1]:.3f}](n={len(pq)}) "
            f"{pos}"
        )
    print(
        "* = single-match team: cluster CI degenerate (no between-match variance observed)"
    )


if __name__ == "__main__":
    main()
