"""Pin the regret-affordance loop test (Track 5, nulled).

Regret dies at receipt: n_viable clears nothing; best-margin clears
levels but not match-consistency (4/7). Verdict in choice.md.

Regenerable: python3 scripts/loop_regret_affordance.py --bank
(banked pools only, no raw). CI pins the banked file instead.
"""

import pickle


def _rows():
    return pickle.load(open("data/pooled/idsse_loop_regret.pkl", "rb"))


def _spearman(xs, ys):
    rx = _rank(xs)
    ry = _rank(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    return cov / (vx * vy) ** 0.5


def _rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    for r, i in enumerate(order):
        ranks[i] = r + 1
    return ranks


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
            "regret_a",
            "n_viable_b",
            "best_margin_b",
        }
        for r in rows
    )
    assert all(r["regret_a"] >= 0 for r in rows)
    ctl = [r for r in rows if r["controlled_a"]]
    turn = [r for r in rows if not r["controlled_a"]]
    assert len(ctl) == 655
    assert len(turn) == 497
    assert sum(1 for r in ctl if r["gap_s"] <= 5.0) == 225
    assert sum(1 for r in turn if r["gap_s"] <= 5.0) == 227


def test_loop_regret_nulled():
    rows = _rows()
    ctl = [r for r in rows if r["controlled_a"]]
    g5c = [r for r in ctl if r["gap_s"] <= 5.0]

    def sp(sub, key):
        return round(_spearman([r["regret_a"] for r in sub], [r[key] for r in sub]), 3)

    # Viable size clears nothing on either bar.
    assert sp(ctl, "n_viable_b") == 0.038
    assert sp(g5c, "n_viable_b") == 0.133
    # Best margin clears levels...
    assert sp(ctl, "best_margin_b") == 0.194
    assert sp(g5c, "best_margin_b") == 0.407
    # ...but not match-consistency (needs >= 5/7 positive).
    per_match = {}
    for m in sorted({r["match"] for r in ctl}):
        sub = [r for r in ctl if r["match"] == m]
        per_match[m] = sp(sub, "best_margin_b")
    assert sum(1 for v in per_match.values() if v > 0) == 4
    assert per_match["J03WN1"] == 0.368
    assert per_match["J03WOY"] == -0.158
