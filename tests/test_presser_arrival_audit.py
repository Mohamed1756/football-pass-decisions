"""Pin the presser-arrival residual baseline (slice -1).

Regenerable: python3 scripts/audit_presser_arrival.py --bank
(needs /tmp/idsse_raw). CI pins the banked file instead.
"""

import pickle
import statistics


def _rows():
    return pickle.load(open("data/pooled/idsse_presser_arrival_audit.pkl", "rb"))


def test_audit_pool_shape():
    rows = _rows()
    assert len(rows) == 1160
    assert all(
        set(r)
        == {
            "match",
            "start_frame",
            "complete",
            "pred_s",
            "obs_s",
            "obs_1m_s",
            "obs_05m_s",
            "closed",
        }
        for r in rows
    )
    # Same conditioning as the retention pool: identical join keys.
    ret = pickle.load(open("data/pooled/idsse_retention_labeled.pkl", "rb"))
    assert {(r["match"], r["start_frame"]) for r in rows} == {
        (r["match"], r["pass_idx"]) for r in ret
    }


def test_audit_baseline_numbers():
    rows = _rows()
    scored = [r for r in rows if r["closed"] is not None]
    assert len(scored) == 1160  # no unscorable rows under measured conditioning
    closed = [r for r in scored if r["closed"]]
    open_ = [r for r in scored if not r["closed"]]
    assert len(closed) == 441
    assert len(open_) == 719
    assert round(len(closed) / len(scored), 3) == 0.380
    resid = sorted(r["pred_s"] - r["obs_s"] for r in closed)
    assert round(statistics.median(resid), 3) == 0.353
    assert round(statistics.fmean(resid), 3) == 0.264
    assert round(resid[len(resid) // 4], 3) == 0.038
    assert round(resid[3 * len(resid) // 4], 3) == 0.520
    assert round(statistics.median([r["pred_s"] for r in closed]), 3) == 0.950
    assert round(statistics.median([r["pred_s"] for r in open_]), 3) == 1.715
    # Radius sweep (slice 2 step 0): residual halves with radius —
    # the 2 m yardstick was mostly contest-radius artifact.
    for key, n, med in (("obs_1m_s", 241, 0.193), ("obs_05m_s", 125, 0.100)):
        sub = [r["pred_s"] - r[key] for r in scored if r[key] is not None]
        assert len(sub) == n
        assert round(statistics.median(sub), 3) == med
