"""Logistic-vs-lookup contest on broadcast live margins, pre-registered.

Contest: 2-param logistic P(fail|m), MLE on a seeded train half of the
14,822 banked (margin, outcome) live rows, vs the WC2022 decile lookup.
Judged on the held-out half. Bar (fixed before running): the logistic
banks a fitted form ONLY on a >=10 nat OOS win; anything less (or a
loss) is a documented negative and the decile lookup stands.
Same-league halves are a weaker judge than held-out leagues (no second
broadcast pool exists); stated, not hidden.

Also reports the monotone gradient per half (headline robustness) and
the non-viable fail rate (the lower-asymptote check that sank the form
on 360: chosen non-viable margins fail ~0.30-0.34 there vs ~0.8
predicted). Read-only on the banked pool; nothing banked here either way.
"""

import math
import pickle
import random
import sys

sys.path.insert(0, ".")

from src.models.pressing.calibration import DECILE_INCOMPLETION_RATE, margin_decile

POOL_PATH = "data/pooled/skillcorner_targeted_frozen_live.pkl"
SEED = 20261127
BAR_NATS = 10.0
WIN = "live"


def _fit_beta(rows):
    """Grid-search MLE over (tau, sigma), returned as (b0, b1).

    Newton diverges on this pool (near-separation drives sigma to 0),
    so bound the search and take the grid minimum. Coarse but global;
    the contest needs an honest optimum, not a fast one.
    """
    data = [(m, 0.0 if c else 1.0) for m, c in rows]
    best = (float("inf"), 0.0, 0.5)
    tau = -8.0
    while tau <= 8.0:
        sig = 0.05
        while sig <= 8.0:
            nll = 0.0
            for m, y in data:
                p = 1.0 / (1.0 + math.exp(min(500.0, max(-500.0, (tau - m) / sig))))
                p = min(1.0 - 1e-12, max(1e-12, p))
                nll -= math.log(1.0 - p) if y else math.log(p)
            if nll < best[0]:
                best = (nll, tau, sig)
            sig *= 1.15
        tau += 0.05
    _, bt, bs = best
    return bt / bs, -1.0 / bs


def _pfail(m, b0, b1):
    return 1.0 / (1.0 + math.exp(min(500.0, max(-500.0, b0 + b1 * m))))


def _nll(rows, prob):
    ll = 0.0
    for m, c in rows:
        p = min(1.0 - 1e-12, max(1e-12, prob(m)))
        ll += math.log(p) if c else math.log(1.0 - p)
    return -ll


def _mono(rows):
    from collections import defaultdict

    bins = defaultdict(lambda: [0, 0])
    for m, c in rows:
        bins[margin_decile(m)][0] += c
        bins[margin_decile(m)][1] += 1
    rates = [bins[d][0] / bins[d][1] for d in sorted(bins)]
    return rates, all(a >= b for a, b in zip(rates, rates[1:]))


def main() -> None:
    frozen, live = pickle.load(open(POOL_PATH, "rb"))
    assert len(frozen) == len(live) == 14822
    rng = random.Random(SEED)
    idx = list(range(len(live)))
    rng.shuffle(idx)
    half = len(idx) // 2
    te = [live[i] for i in idx[:half]]
    tr = [live[i] for i in idx[half:]]
    b0, b1 = _fit_beta(tr)
    tau, sigma = -b0 / b1, -1.0 / b1
    print(f"train n={len(tr)} test n={len(te)}")
    print(f"beta0={b0:.4f} beta1={b1:.4f} tau={tau:.3f}s sigma={sigma:.3f}s")
    nll_log = _nll(te, lambda m: _pfail(m, b0, b1))
    nll_dec = _nll(te, lambda m: DECILE_INCOMPLETION_RATE[margin_decile(m) - 1])
    print(
        f"test nll_logistic={nll_log:.1f} nll_decile={nll_dec:.1f} gap={nll_dec - nll_log:+.1f}"
    )
    print(
        "verdict:",
        "BANK (gap>=%.0f)" % BAR_NATS
        if nll_dec - nll_log >= BAR_NATS
        else "negative holds (gap<%.0f): decile lookup stands" % BAR_NATS,
    )
    for name, rows in (("train", tr), ("test", te)):
        rates, mono = _mono(rows)
        print(
            f"{name}: "
            + " ".join(f"d{i + 1}={r:.3f}" for i, r in enumerate(rates))
            + f" mono={mono}"
        )
    b0f, b1f = _fit_beta([r for r in frozen])
    tf, sf = -b0f / b1f, -1.0 / b1f
    print(f"frozen-shape fit (descriptive): tau={tf:.3f}s sigma={sf:.3f}s")
    neg = [(m, c) for m, c in live if m < 0.0]
    nvn = sum(1 for _, c in neg if c) / max(len(neg), 1)
    print(f"non-viable n={len(neg)} fail={nvn:.3f}")


if __name__ == "__main__":
    main()
