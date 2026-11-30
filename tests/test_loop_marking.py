"""Pin the marking-persistence loop test (Track 3, SURVIVED).

marking_dist_m at receipt -> next pre_press_m: ctl r = +0.245,
gap5ctl +0.547, positive in all zones and all 7 matches.
Verdict in freeze.md.

Regenerable: python3 scripts/loop_marking_press.py --bank
(banked pools only, no raw). CI pins the banked file instead.
"""

import pickle


def _rows():
    return pickle.load(open("data/pooled/idsse_loop_marking.pkl", "rb"))


def _pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    vx = sum((a - mx) ** 2 for a in xs)
    vy = sum((b - my) ** 2 for b in ys)
    return cov / (vx * vy) ** 0.5 if vx and vy else 0.0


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
            "marking_a",
            "pre_press_b",
        }
        for r in rows
    )
    assert all(r["marking_a"] < 99.0 for r in rows)
    ctl = [r for r in rows if r["controlled_a"]]
    turn = [r for r in rows if not r["controlled_a"]]
    assert len(ctl) == 655
    assert len(turn) == 497
    assert sum(1 for r in ctl if r["gap_s"] <= 5.0) == 225
    assert sum(1 for r in turn if r["gap_s"] <= 5.0) == 227


def test_loop_marking_survived():
    rows = _rows()
    ctl = [r for r in rows if r["controlled_a"]]
    turn = [r for r in rows if not r["controlled_a"]]
    g5c = [r for r in ctl if r["gap_s"] <= 5.0]
    g5t = [r for r in turn if r["gap_s"] <= 5.0]

    def r(sub):
        return round(
            _pearson([x["marking_a"] for x in sub], [x["pre_press_b"] for x in sub]), 3
        )

    assert r(ctl) == 0.245
    assert r(turn) == 0.055
    assert r(g5c) == 0.547
    assert r(g5t) == 0.262
    per_match = {}
    for m in sorted({r["match"] for r in ctl}):
        sub = [r for r in ctl if r["match"] == m]
        per_match[m] = r(sub)
    assert per_match == {
        "J03WMX": 0.234,
        "J03WN1": 0.171,
        "J03WOH": 0.132,
        "J03WOY": 0.141,
        "J03WQQ": 0.262,
        "J03WR9": 0.205,
        "J03WPY": 0.366,
    }
    assert all(v > 0.10 for v in per_match.values())
    zones = {}
    for z in ("def", "mid", "att"):
        sub = [r for r in ctl if r["zone_a"] == z]
        zones[z] = r(sub)
    assert zones == {"def": 0.298, "mid": 0.149, "att": 0.296}
