"""Pin the turnover-gradient loop audit (Track 7, killed as a difference).

No gradient clears the conjunction: control |D| <= 0.044, flip load
|D| = 0.040, turn load clears pooled (0.160) but not gap5 (0.089).
Finding stands: failures mirror successes; structured freezes keep
their gradients across turnovers. Verdict in retention.md.

Regenerable: python3 scripts/loop_turnover_gradient.py --bank
(banked pools only, no raw). CI pins the banked file instead.
"""

import pickle


def _rows():
    return pickle.load(open("data/pooled/idsse_loop_turnover.pkl", "rb"))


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
            "flip",
            "controlled_b",
            "cushion_b",
            "rank0_b",
            "nviable_b",
        }
        for r in rows
    )
    ctl = [r for r in rows if r["controlled_a"]]
    turn = [r for r in rows if not r["controlled_a"]]
    assert len(ctl) == 655
    assert len(turn) == 497
    assert sum(1 for r in turn if r["flip"]) == 157
    assert sum(1 for r in turn if not r["flip"]) == 340


def _control_grad(rows, med):
    hi = [r for r in rows if r["cushion_b"] > med]
    lo = [r for r in rows if r["cushion_b"] <= med]
    return sum(1 for r in hi if r["controlled_b"]) / len(hi) - sum(
        1 for r in lo if r["controlled_b"]
    ) / len(lo)


def _load_grad(rows):
    hi = [r for r in rows if r["nviable_b"] <= 7]
    lo = [r for r in rows if r["nviable_b"] >= 10]
    return sum(1 for r in hi if r["rank0_b"]) / len(hi) - sum(
        1 for r in lo if r["rank0_b"]
    ) / len(lo)


def test_loop_turnover_mirrors():
    import statistics

    rows = _rows()
    ctl = [r for r in rows if r["controlled_a"]]
    turn = [r for r in rows if not r["controlled_a"]]
    flip = [r for r in turn if r["flip"]]
    same = [r for r in turn if not r["flip"]]
    med = statistics.median(r["cushion_b"] for r in rows)
    assert round(med, 3) == 0.383
    cg = {
        n: round(_control_grad(s, med), 3)
        for n, s in (("ctl", ctl), ("turn", turn), ("flip", flip), ("same", same))
    }
    assert cg == {"ctl": 0.192, "turn": 0.148, "flip": 0.159, "same": 0.141}
    lg = {
        n: round(_load_grad(s), 3)
        for n, s in (("ctl", ctl), ("turn", turn), ("flip", flip), ("same", same))
    }
    assert lg == {"ctl": 0.527, "turn": 0.367, "flip": 0.486, "same": 0.308}
    # Pooled turn-load clears 0.15 but gap5 does not replicate it.
    g5c = [r for r in ctl if r["gap_s"] <= 5.0]
    g5t = [r for r in turn if r["gap_s"] <= 5.0]
    assert round(abs(_load_grad(g5t) - _load_grad(g5c)), 3) == 0.089
    assert round(abs(lg["turn"] - lg["ctl"]), 3) == 0.160
    assert abs(abs(lg["flip"] - lg["ctl"]) - 0.040) < 0.002
