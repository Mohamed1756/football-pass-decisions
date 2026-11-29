"""Pin the presser sprint-profile measurement (slice 1).

Falsifier verdict: REJECTED. Assumed burst 3.5 m/s^2 to 8.5 m/s cap
describes neither stratum on any of 7 matches (still a_eff 0.55,
moving 0.32; cap p95 6.08 < 7.5 observed threshold). Naive medians
are not installed as a replacement (wrong direction vs the +0.353 s
residual yardstick); the radius confound is slice 2's first check.

Regenerable: python3 scripts/fit_presser_profile.py --bank
(banked pools only, no raw). CI pins the banked file instead.
"""

import pickle
import statistics


def _rows():
    return pickle.load(open("data/pooled/idsse_presser_profile.pkl", "rb"))


def _med(xs):
    return round(statistics.median(xs), 2)


def test_profile_pool_shape():
    rows = _rows()
    assert len(rows) == 2320
    assert all(
        set(r)
        == {
            "match",
            "start_frame",
            "side_rank",
            "complete",
            "stratum",
            "c0_ms",
            "c_peak_ms",
            "t_peak_s",
            "a_eff_ms2",
        }
        for r in rows
    )
    still = [r for r in rows if r["stratum"] == "still"]
    moving = [r for r in rows if r["stratum"] == "moving"]
    assert len(still) == 174
    assert len(moving) == 2146
    assert all(r["a_eff_ms2"] is not None for r in rows)  # no t_peak==0


def test_profile_falsifier_numbers():
    rows = _rows()
    still = [r for r in rows if r["stratum"] == "still"]
    moving = [r for r in rows if r["stratum"] == "moving"]
    assert _med([r["c_peak_ms"] for r in still]) == 0.61
    assert _med([r["a_eff_ms2"] for r in still]) == 0.55
    assert _med([r["t_peak_s"] for r in still]) == 0.96
    assert _med([r["c_peak_ms"] for r in moving]) == 2.81
    assert _med([r["a_eff_ms2"] for r in moving]) == 0.32
    assert _med([r["t_peak_s"] for r in moving]) == 0.20
    per_match_acc = {
        m: _med([r["a_eff_ms2"] for r in rows if r["match"] == m])
        for m in sorted({r["match"] for r in rows})
    }
    assert per_match_acc == {
        "J03WMX": 0.51,
        "J03WN1": 0.29,
        "J03WOH": 0.39,
        "J03WOY": 0.47,
        "J03WPY": 0.18,
        "J03WQQ": 0.30,
        "J03WR9": 0.42,
    }
    peaks = sorted(r["c_peak_ms"] for r in rows)
    assert round(peaks[int(len(peaks) * 0.95)], 2) == 6.08
    assert sum(1 for r in rows if r["c0_ms"] < 0) == 465
