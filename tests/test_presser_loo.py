"""Pin the LOO lockout adjudication (attribution Level 2, KILLED).

Per-defender mean LOO deltas do not spread beyond label-shuffling
noise (permutation p=0.385, 500 shuffles, seed 20261130). Attribution
stays pooled; individuals describe running styles, not lockout value.

Regenerable: python3 scripts/lockout_presser_loo.py --bank
(needs /tmp/idsse_raw). CI pins the banked file instead.
"""

import pickle
import random


def _rows():
    return pickle.load(open("data/pooled/idsse_presser_loo.pkl", "rb"))


def _defenders():
    return pickle.load(open("data/pooled/idsse_presser_loo_defenders.pkl", "rb"))


def test_loo_pool_shape():
    rows = _rows()
    assert len(rows) == 12609
    assert all(
        set(r)
        == {
            "match",
            "start_frame",
            "defender_pid",
            "binding",
            "margin_full",
            "loo_delta",
        }
        for r in rows
    )
    prof = _defenders()
    assert len(prof) == 215
    assert sum(p["n"] for p in prof) == 12609
    elig = [p for p in prof if p["n"] >= 15]
    assert len(elig) == 178


def test_loo_killed():
    prof = _defenders()
    elig = [p for p in prof if p["n"] >= 15]
    means = [p["loo_mean"] for p in elig]
    spread = round(max(means) - min(means), 3)
    assert spread == 0.240
    br = [p["bind_rate"] for p in elig]
    assert round(min(br), 3) == 0.0
    assert round(max(br), 3) == 0.277
    # Permutation null, same seed as the script: deterministic recheck.
    rows = _rows()
    by_match = {}
    for r in rows:
        by_match.setdefault(r["match"], []).append(r)
    rng = random.Random(20261130)
    ge = 0
    B = 500
    for _ in range(B):
        pmeans = []
        for m, rs in by_match.items():
            pids = [r["defender_pid"] for r in rs]
            rng.shuffle(pids)
            agg = {}
            for r, pid in zip(rs, pids):
                agg.setdefault(pid, []).append(r["loo_delta"])
            for pid, ds in agg.items():
                if len(ds) >= 15:
                    pmeans.append(sum(ds) / len(ds))
        if pmeans and max(pmeans) - min(pmeans) >= spread - 1e-9:
            ge += 1
    assert round((1 + ge) / (1 + B), 3) == 0.385
