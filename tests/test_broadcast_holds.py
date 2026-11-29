"""Broadcast hold durations: replication of the attempt gate at broadcast pace.

Banked by scripts/label_broadcast_holds.py from 20 A-League matches.
Same clock as gate 1 (receipt to next possession start; cut, never
censored): 11,034 holds, 12 cut. Pre-registered bar: mid zone fastest,
pass exits above half everywhere, overall median inside [1.0, 4.0] s.
"""

import pickle
import statistics
from collections import defaultdict

POOL_PATH = "data/pooled/skillcorner_holds_labeled.pkl"


def _load():
    return pickle.load(open(POOL_PATH, "rb"))


def test_broadcast_holds_pool_pinned():
    rows = _load()
    assert len(rows) == 11034
    by_zone = defaultdict(list)
    for r in rows:
        by_zone[r["zone"]].append(r)
    assert {z: len(v) for z, v in by_zone.items()} == {
        "def": 2750,
        "mid": 5555,
        "att": 2729,
    }
    assert sum(1 for r in rows if r["hold_exit"] not in ("pass", "loss")) == 0
    assert all(r["hold_s"] > 0 for r in rows)


def test_broadcast_hold_ordering_replicates():
    rows = _load()
    by_zone = defaultdict(list)
    for r in rows:
        by_zone[r["zone"]].append(r["hold_s"])
    med = {z: statistics.median(v) for z, v in by_zone.items()}
    assert med["mid"] < med["def"]
    assert med["mid"] < med["att"]
    assert 1.0 <= statistics.median(r["hold_s"] for r in rows) <= 4.0


def test_broadcast_hold_exits_pass_dominant():
    rows = _load()
    by_zone = defaultdict(list)
    for r in rows:
        by_zone[r["zone"]].append(r["hold_exit"])
    for z, exits in by_zone.items():
        assert sum(1 for e in exits if e == "pass") / len(exits) > 0.5, z
