"""Pin the presser engagement-latency measurement (slice 2).

Turn-in instrument: onset = first post-event frame inside 45 deg of
the intercept direction (3-frame smoothed, speed-gated); pre-read at
start-1 splits already-oriented (reaction-only, unobserved) from
turners. Stationary keep the 0.25 s floor, disclosed.

Regenerable: python3 scripts/fit_presser_latency.py --bank
(needs /tmp/idsse_raw). CI pins the banked file instead.
"""

import pickle
import statistics


def _rows():
    return pickle.load(open("data/pooled/idsse_presser_latency.pkl", "rb"))


def test_latency_pool_shape():
    rows = _rows()
    assert len(rows) == 1160
    assert all(
        set(r)
        == {
            "match",
            "start_frame",
            "complete",
            "mover",
            "latency_s",
            "anticipation",
            "reason",
        }
        for r in rows
    )
    ret = pickle.load(open("data/pooled/idsse_retention_labeled.pkl", "rb"))
    assert {(r["match"], r["start_frame"]) for r in rows} == {
        (r["match"], r["pass_idx"]) for r in ret
    }


def test_latency_numbers():
    rows = _rows()
    movers = [r for r in rows if r["mover"]]
    assert len(movers) == 1116
    assert sum(1 for r in rows if r["reason"] == "stationary") == 44
    assert sum(1 for r in rows if r["reason"] == "already-oriented") == 871
    assert sum(1 for r in rows if r["reason"] == "unknown-pre") == 4
    assert sum(1 for r in rows if r["reason"] == "unoriented") == 183
    lat = sorted(r["latency_s"] for r in movers if r["latency_s"] is not None)
    assert len(lat) == 58
    assert round(statistics.median(lat), 3) == 0.380
    assert round(lat[len(lat) // 4], 3) == 0.120
    assert round(lat[3 * len(lat) // 4], 3) == 0.560
