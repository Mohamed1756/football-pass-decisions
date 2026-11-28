"""Broadcast choice sets: full-pitch rank-0 share and choice gradient.

Banked by scripts/label_broadcast_choice_sets.py from 20 A-League
matches (10 Hz broadcast tracking, provider targeted receivers as
ground-truth choices). Full-pitch sets (n_outlets == 10 throughout):
the load gradient is flat by construction, so the finding is the
level, not the shape.
"""

import collections
import pickle

POOL_PATH = "data/pooled/skillcorner_choice_sets_labeled.pkl"


def test_broadcast_choice_pool_pinned():
    rows = pickle.load(open(POOL_PATH, "rb"))
    assert len(rows) == 15951
    assert len({r["match"] for r in rows}) == 20
    assert all(r["n_outlets"] == 10 for r in rows)
    assert sum(1 for r in rows if r["chosen_rank"] == 0) == 1709
    assert sum(1 for r in rows if r["chosen_rank"] <= 1) == 5847
    assert sum(1 for r in rows if r["passer_fallback"]) == 41
    assert sum(1 for r in rows if not r["complete"]) == 2544
    assert sum(1 for r in rows if r["meet_lag_frames"] is None) == 4905


def test_broadcast_choice_gradient_monotone():
    rows = pickle.load(open(POOL_PATH, "rb"))
    by_rank = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        k = min(r["chosen_rank"], 6)
        by_rank[k][0] += not r["complete"]
        by_rank[k][1] += 1
    rates = [by_rank[k][0] / by_rank[k][1] for k in sorted(by_rank)]
    assert rates == sorted(rates), rates
    assert rates[0] < 0.05
    assert rates[-1] > 0.35


def test_broadcast_rank0_is_uniform_plus_noise():
    rows = pickle.load(open(POOL_PATH, "rb"))
    assert abs(sum(1 for r in rows if r["chosen_rank"] == 0) / len(rows) - 0.10) < 0.01
