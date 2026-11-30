"""Pin the tempo-contagion loop test (Track 4, nulled).

Hold duration does not propagate: zone-demeaned Spearman +0.044 ctl,
within-zone best +0.091 (def), fast/slow split moves def only.
Verdict in attempt.md. Pair medians reproduce the pinned zone fit.

Regenerable: python3 scripts/loop_tempo_hold.py --bank
(banked pools only, no raw). CI pins the banked file instead.
"""

import pickle
import statistics


def _rows():
    return pickle.load(open("data/pooled/idsse_loop_tempo.pkl", "rb"))


def _rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    for r, i in enumerate(order):
        ranks[i] = r + 1
    return ranks


def _pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    vx = sum((a - mx) ** 2 for a in xs)
    vy = sum((b - my) ** 2 for b in ys)
    return cov / (vx * vy) ** 0.5 if vx and vy else 0.0


def _spearman(xs, ys):
    return _pearson(_rank(xs), _rank(ys))


def test_loop_pool_shape():
    rows = _rows()
    assert len(rows) == 1152
    assert all(
        set(r)
        == {
            "match",
            "pass_idx_a",
            "controlled_a",
            "gap_s",
            "zone_a",
            "hold_a",
            "hold_b",
            "hold_exit_a",
        }
        for r in rows
    )
    assert all(r["hold_a"] is not None and r["hold_b"] is not None for r in rows)
    ctl = [r for r in rows if r["controlled_a"]]
    assert len(ctl) == 655
    # Pair-derived zone medians reproduce the pinned fit exactly.
    for z, med in (("def", 2.56), ("mid", 2.24), ("att", 2.68)):
        zs = sorted(r["hold_a"] for r in ctl if r["zone_a"] == z)
        assert zs[len(zs) // 2] == med


def test_loop_tempo_nulled():
    rows = _rows()
    ctl = [r for r in rows if r["controlled_a"]]
    zmed = {}
    for z in ("def", "mid", "att"):
        zs = sorted(r["hold_a"] for r in ctl if r["zone_a"] == z)
        zmed[z] = zs[len(zs) // 2]
    xd = [r["hold_a"] - zmed[r["zone_a"]] for r in ctl]
    yd = [r["hold_b"] - zmed[r["zone_a"]] for r in ctl]
    assert round(_spearman(xd, yd), 3) == 0.044
    zones = {}
    for z in ("def", "mid", "att"):
        sub = [r for r in ctl if r["zone_a"] == z]
        zones[z] = round(
            _spearman([r["hold_a"] for r in sub], [r["hold_b"] for r in sub]), 3
        )
    assert zones == {"def": 0.091, "mid": -0.003, "att": 0.069}
    splits = {}
    for z in ("def", "mid", "att"):
        sub = [r for r in ctl if r["zone_a"] == z]
        fast = statistics.median([r["hold_b"] for r in sub if r["hold_a"] <= 3.0])
        slow = statistics.median([r["hold_b"] for r in sub if r["hold_a"] > 3.0])
        splits[z] = round(slow - fast, 2)
    assert splits == {"def": 0.48, "mid": -0.04, "att": 0.0}
