"""Pin the presser-config swap adjudication (slice 3).

RETAIN base: MEAS-A fails the gradient shape (d1 0.353 vs 0.397,
d1-d4 monotone broken) and moves the 0.5 m residual away from 0
(0.256 vs 0.100); MEAS-B is worse (0.386). Flips stay under 2%
either way. Assumed constants retained as measured-supported.

Regenerable: python3 scripts/swap_presser_config.py --bank
(needs /tmp/idsse_raw). CI pins the banked file instead.
"""

import pickle
import statistics


def _swap():
    return pickle.load(open("data/pooled/idsse_presser_swap_margins.pkl", "rb"))


def _obs05():
    audit = pickle.load(open("data/pooled/idsse_presser_arrival_audit.pkl", "rb"))
    return {(r["match"], r["start_frame"]): r["obs_05m_s"] for r in audit}


def _shape(rows):
    s = sorted(rows, key=lambda r: r[3])
    n = len(s)
    rates = []
    for d in range(10):
        seg = s[d * n // 10 : (d + 1) * n // 10]
        rates.append(sum(1 for r in seg if not r[2]) / len(seg))
    return rates[0], all(rates[i] >= rates[i + 1] for i in range(3)), rates


def test_swap_pool_shape():
    cfgs = _swap()
    assert set(cfgs) == {"BASE", "MEAS-A", "MEAS-B"}
    for rows in cfgs.values():
        assert len(rows) == 1160
        assert all(len(r) == 5 for r in rows)
    keys = {(m, s) for m, s, c, mg, tp in cfgs["BASE"]}
    ret = pickle.load(open("data/pooled/idsse_retention_labeled.pkl", "rb"))
    assert keys == {(r["match"], r["pass_idx"]) for r in ret}


def test_swap_verdict_retain():
    cfgs = _swap()
    obs05 = _obs05()
    d1, mono4, vec = _shape(cfgs["BASE"])
    assert round(d1, 3) == 0.397
    assert round(vec[4], 3) == 0.103 and round(vec[5], 3) == 0.121  # pinned bump
    base_res = statistics.median(
        tp - obs05[(m, s)]
        for m, s, c, mg, tp in cfgs["BASE"]
        if obs05.get((m, s)) is not None
    )
    assert round(base_res, 3) == 0.100
    for name, d1want, mono4want, reswant, flipswant in (
        ("MEAS-A", 0.353, False, 0.256, 5),
        ("MEAS-B", 0.353, False, 0.386, 10),
    ):
        rows = cfgs[name]
        d1, mono4, _ = _shape(rows)
        assert round(d1, 3) == d1want
        assert mono4 == mono4want
        assert abs(round(d1 - 0.397, 3)) >= 0.03  # d1 drifts past tolerance
        sub = [
            tp - obs05[(m, s)]
            for m, s, c, mg, tp in rows
            if obs05.get((m, s)) is not None
        ]
        assert len(sub) == 125
        assert round(statistics.median(sub), 3) == reswant
        assert round(statistics.median(sub) - base_res, 3) > 0.05  # away from 0
        bmg = [mg for _, _, _, mg, tp in cfgs["BASE"]]
        nmg = [mg for _, _, _, mg, tp in rows]
        flips = sum(1 for b, n in zip(bmg, nmg) if (b > 0) != (n > 0))
        assert flips == flipswant
        assert flips / len(bmg) < 0.02
