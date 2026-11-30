"""Loop Track 3: marking resets (Slice 2).

Reception-instant proximity a[marking_dist_m] -> next b[pre_press_m].
Shared contract (docs/loop-bets.md): pair index on the 1,159
non-null-pre rows, corpse constants reproduced, primary on 655
controlled pairs + 225 gap5ctl, mandatory turnover splits.

Survives iff Pearson r >= +0.15 ctl AND >= +0.20 gap5ctl, r > +0.10
in every zone and >= 5/7 matches. marking_dist_m used as banked
(99.0 sentinel = missing player, excluded and counted).

Writes data/pooled/idsse_loop_marking.pkl with --bank. Run:
  python3 scripts/loop_marking_press.py [--bank]
"""

import argparse
import math
import pickle
import sys

sys.path.insert(0, ".")

MATCHES = ["J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WQQ", "J03WR9", "J03WPY"]
SENTINEL_M = 99.0


def _zone(x_m: float) -> str:
    return "def" if x_m < 35.0 else ("mid" if x_m < 70.0 else "att")


def _pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    vx = sum((a - mx) ** 2 for a in xs)
    vy = sum((b - my) ** 2 for b in ys)
    if vx == 0 or vy == 0:
        return 0.0
    return cov / math.sqrt(vx * vy)


def build_pairs():
    ret = pickle.load(open("data/pooled/idsse_retention_labeled.pkl", "rb"))
    base = [r for r in ret if r["pre_press_m"] is not None]
    assert len(base) == 1159
    by_match = {}
    for r in base:
        by_match.setdefault(r["match"], []).append(r)
    for m in by_match:
        by_match[m].sort(key=lambda r: r["pass_idx"])
    pairs = []
    for m in MATCHES:
        rows = by_match[m]
        for a, b in zip(rows, rows[1:]):
            pairs.append((a, b, (b["pass_idx"] - a["pass_idx"]) / 25.0))
    assert len(pairs) == 1152
    assert (
        abs(
            _pearson(
                [a["delta_press_m"] for a, b, g in pairs],
                [b["pre_press_m"] for a, b, g in pairs],
            )
            - 0.101
        )
        < 0.005
    )
    ctl = [p for p in pairs if p[0]["controlled"]]
    assert (
        abs(
            _pearson(
                [a["delta_press_m"] for a, b, g in ctl],
                [b["pre_press_m"] for a, b, g in ctl],
            )
            - 0.017
        )
        < 0.005
    )
    out = []
    for a, b, gap in pairs:
        out.append(
            {
                "match": a["match"],
                "pass_idx_a": a["pass_idx"],
                "controlled_a": a["controlled"],
                "gap_s": round(gap, 2),
                "zone_a": _zone(a["recept_x_m"]),
                "marking_a": a["marking_dist_m"],
                "pre_press_b": b["pre_press_m"],
            }
        )
    return out


def corr(sub):
    xs = [r["marking_a"] for r in sub]
    ys = [r["pre_press_b"] for r in sub]
    return round(_pearson(xs, ys), 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", action="store_true")
    args = ap.parse_args()
    rows = build_pairs()
    sent = [r for r in rows if r["marking_a"] >= SENTINEL_M]
    print(f"pairs={len(rows)} sentinel-marking rows={len(sent)} (excluded from r)")
    rows = [r for r in rows if r["marking_a"] < SENTINEL_M]
    ctl = [r for r in rows if r["controlled_a"]]
    turn = [r for r in rows if not r["controlled_a"]]
    g5c = [r for r in ctl if r["gap_s"] <= 5.0]
    g5t = [r for r in turn if r["gap_s"] <= 5.0]
    print(f"ctl={len(ctl)} turn={len(turn)} gap5ctl={len(g5c)} gap5turn={len(g5t)}")
    print(
        f"ctl r={corr(ctl)} turn r={corr(turn)} gap5ctl r={corr(g5c)} gap5turn r={corr(g5t)}"
    )
    signs = {}
    for m in MATCHES:
        sub = [r for r in ctl if r["match"] == m]
        if len(sub) > 5:
            signs[m] = corr(sub)
    print(f"per-match r (ctl): {signs}")
    for z in ("def", "mid", "att"):
        sub = [r for r in ctl if r["zone_a"] == z]
        if len(sub) > 5:
            print(f"zone {z}: n={len(sub)} r={corr(sub)}")
    if args.bank:
        with open("data/pooled/idsse_loop_marking.pkl", "wb") as f:
            pickle.dump(rows, f)
        print(f"banked {len(rows)} pairs -> data/pooled/idsse_loop_marking.pkl")


if __name__ == "__main__":
    main()
