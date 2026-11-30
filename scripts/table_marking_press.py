"""Marking-conditioned pre_press table (Track 3 follow-up).

Descriptive only, no refits: mean next-freeze press access by
reception-instant marking quartile, all 1,159 non-null-pre rows.
Lets freeze readers condition pre_press on marking instead of
reading the raw number. Prints the table; the test pins it.
"""

import pickle
import statistics

qs = [0.0, 0.25, 0.5, 0.75, 1.0]


def main() -> None:
    ret = pickle.load(open("data/pooled/idsse_retention_labeled.pkl", "rb"))
    rows = [r for r in ret if r["pre_press_m"] is not None]
    ms = sorted(r["marking_dist_m"] for r in rows)
    cuts = [ms[min(int(q * len(ms)), len(ms) - 1)] for q in qs]
    print(f"marking quartile cuts: {[round(c, 2) for c in cuts]}")
    for i in range(4):
        lo, hi = cuts[i], cuts[i + 1]
        sub = [
            r
            for r in rows
            if (
                r["marking_dist_m"] >= lo
                and (r["marking_dist_m"] < hi or (i == 3 and r["marking_dist_m"] <= hi))
            )
        ]
        print(
            f"Q{i + 1} [{lo:.2f},{hi:.2f}]: n={len(sub)} mean_pre_press={round(statistics.fmean([r['pre_press_m'] for r in sub]), 2)}"
        )


if __name__ == "__main__":
    main()
