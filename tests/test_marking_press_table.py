"""Pin the marking-conditioned pre_press table (Track 3 follow-up).

Descriptive: mean next-freeze press access by marking quartile.
Recomputed from the banked retention pool; script prints it.

Regenerable: python3 scripts/table_marking_press.py (banked pool
only, no raw). CI pins the recomputation.
"""

import pickle
import statistics


def test_marking_press_table():
    ret = pickle.load(open("data/pooled/idsse_retention_labeled.pkl", "rb"))
    rows = [r for r in ret if r["pre_press_m"] is not None]
    assert len(rows) == 1159
    ms = sorted(r["marking_dist_m"] for r in rows)
    cuts = [ms[min(int(q * len(ms)), len(ms) - 1)] for q in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert [round(c, 2) for c in cuts] == [0.37, 3.23, 5.64, 8.85, 24.81]
    means = []
    for i in range(4):
        lo, hi = cuts[i], cuts[i + 1]
        sub = [
            r
            for r in rows
            if r["marking_dist_m"] >= lo
            and (r["marking_dist_m"] < hi or (i == 3 and r["marking_dist_m"] <= hi))
        ]
        means.append(round(statistics.fmean(r["pre_press_m"] for r in sub), 2))
        assert len(sub) in (288, 289, 290, 291)
    assert means == [2.53, 4.36, 6.26, 10.66]
