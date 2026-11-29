"""Pin the presser-run extraction pool (slice 0).

Regenerable: python3 scripts/label_presser_runs.py --bank
(needs /tmp/idsse_raw). CI pins the banked file instead.
"""

import pickle
from collections import Counter


def _rows():
    return pickle.load(open("data/pooled/idsse_presser_runs.pkl", "rb"))


def test_run_pool_shape():
    rows = _rows()
    assert len(rows) == 2320  # 2 opponents x 1,160 receptions, none missing
    assert Counter((r["match"], r["side_rank"]) for r in rows) == {
        ("J03WMX", 1): 312,
        ("J03WMX", 2): 312,
        ("J03WN1", 1): 285,
        ("J03WN1", 2): 285,
        ("J03WOH", 1): 85,
        ("J03WOH", 2): 85,
        ("J03WOY", 1): 82,
        ("J03WOY", 2): 82,
        ("J03WQQ", 1): 109,
        ("J03WQQ", 2): 109,
        ("J03WR9", 1): 130,
        ("J03WR9", 2): 130,
        ("J03WPY", 1): 157,
        ("J03WPY", 2): 157,
    }
    assert all(len(r["trace"]) == 51 for r in rows)  # 0-2 s at 25 Hz
    assert all(
        set(r)
        == {
            "match",
            "start_frame",
            "target_id",
            "complete",
            "presser_pid",
            "side_rank",
            "dist_to_intercept_m",
            "v0_ms",
            "trace",
            "missing_n",
            "spike_n",
            "truncated",
        }
        for r in rows
    )
    # Same receptions as the retention pool: each join key twice.
    ret = pickle.load(open("data/pooled/idsse_retention_labeled.pkl", "rb"))
    got = Counter((r["match"], r["start_frame"]) for r in rows)
    want = Counter((r["match"], r["pass_idx"]) for r in ret)
    assert set(got) == set(want)
    assert all(v == 2 for v in got.values())


def test_run_pool_completeness():
    rows = _rows()
    assert sum(r["missing_n"] for r in rows) == 0
    assert not any(r["truncated"] for r in rows)
    assert sum(1 for r in rows if r["spike_n"] > 0) == 10
    assert sum(r["spike_n"] for r in rows) == 72
