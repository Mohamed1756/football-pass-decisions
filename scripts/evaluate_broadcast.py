"""Broadcast drift monitor: threshold triggers on new pools, exit code tells.

Compares a candidate choice pool and targeted-margin pool against the
banked baselines. Triggers (operational choices, pinned in
pooled/README.md monitoring): |rank-0 share shift| > 0.05,
|frozen-edge d1 rate shift| > 0.03. Either trips -> FAIL + exit 1
(recalibrate before trusting levels); both hold -> PASS + exit 0.
Defaults point at the banked pools (self-check must pass).

Run: python3 scripts/evaluate_broadcast.py [--choice P] [--targeted P]
"""

import argparse
import pickle
import sys

sys.path.insert(0, ".")

from src.models.pressing.calibration import margin_decile

CHOICE_PATH = "data/pooled/skillcorner_choice_sets_labeled.pkl"
TARGETED_PATH = "data/pooled/skillcorner_targeted_frozen_live.pkl"

RANK0_BASE = 1709 / 15951
D1_BASE = 1948 / 8645


def rank0_share(rows) -> float:
    return sum(1 for r in rows if r["chosen_rank"] == 0) / len(rows)


def d1_rate(pairs) -> tuple:
    """Frozen-edge d1 incompletion; nan when the bin is empty (fails the trigger)."""
    f = sum(1 for m, c in pairs if _decile1(m) and c)
    t = sum(1 for m, c in pairs if _decile1(m))
    return (f / t if t else float("nan")), t


def _decile1(m: float) -> bool:
    try:
        return margin_decile(m) == 1
    except ValueError:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--choice", default=CHOICE_PATH)
    ap.add_argument("--targeted", default=TARGETED_PATH)
    ap.add_argument("--rank0-tol", type=float, default=0.05)
    ap.add_argument("--d1-tol", type=float, default=0.03)
    args = ap.parse_args()
    rows = pickle.load(open(args.choice, "rb"))
    frozen, _ = pickle.load(open(args.targeted, "rb"))
    r0 = rank0_share(rows)
    d1, n1 = d1_rate(frozen)
    fails = 0
    for name, base, got, tol, n in (
        ("rank-0 share", RANK0_BASE, r0, args.rank0_tol, len(rows)),
        ("frozen-edge d1", D1_BASE, d1, args.d1_tol, n1),
    ):
        drift = abs(got - base)
        ok = drift <= tol
        fails += not ok
        print(
            f"{'PASS' if ok else 'FAIL'} {name}: banked={base:.3f} new={got:.3f} "
            f"drift={drift:+.3f} tol={tol:.2f} (n={n})"
        )
    print(
        "PASS all triggers hold"
        if not fails
        else "FAIL recalibrate before trusting levels"
    )
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
