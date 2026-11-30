"""Pin per-defender closing profiles (attribution Level 1, SURVIVED).

191 defenders, 51 eligible (n>=15): eligible median closing-peak
range 0.87-4.25 (spread 3.38) vs median within-defender IQR 2.95.
Individuals separate; Level-2 LOO lockout earns its raw pass.
Role/system confound untested (needs raw rosters).

Regenerable: python3 scripts/profile_presser_individual.py --bank
(banked pools only, no raw). CI pins the banked file instead.
"""

import pickle
import statistics


def _rows():
    return pickle.load(open("data/pooled/idsse_presser_individual.pkl", "rb"))


def test_individual_pool_shape():
    rows = _rows()
    assert len(rows) == 191
    assert all(
        set(r)
        == {
            "match",
            "presser_pid",
            "n",
            "c_peak_med",
            "c_peak_iqr",
            "a_eff_med",
        }
        for r in rows
    )
    assert sum(r["n"] for r in rows) == 2320
    elig = [r for r in rows if r["n"] >= 15]
    assert len(elig) == 51


def test_individual_separation():
    rows = _rows()
    elig = [r for r in rows if r["n"] >= 15]
    meds = [r["c_peak_med"] for r in elig]
    assert round(max(meds) - min(meds), 2) == 3.38
    assert round(statistics.median([r["c_peak_iqr"] for r in elig]), 2) == 2.95
    per_match = {}
    for m in sorted({r["match"] for r in elig}):
        sub = [r for r in elig if r["match"] == m]
        if len(sub) >= 2:
            mm = [r["c_peak_med"] for r in sub]
            per_match[m] = (round(max(mm) - min(mm), 2), len(sub))
    assert per_match == {
        "J03WMX": (2.0, 15),
        "J03WN1": (2.82, 15),
        "J03WOH": (0.86, 2),
        "J03WPY": (1.58, 5),
        "J03WQQ": (2.24, 5),
        "J03WR9": (2.49, 9),
    }
