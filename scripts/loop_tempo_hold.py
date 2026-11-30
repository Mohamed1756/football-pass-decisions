"""Loop Track 4: tempo is situational (reserve sprint).

Hold duration a[hold_s] -> b[hold_s] beyond zone baselines.
Shared contract (docs/loop-bets.md): pair index on the 1,159
non-null-pre rows, corpse constants reproduced, primary on 655
controlled pairs, mandatory turnover splits. gap_s <= 5.0 is
secondary (it truncates hold mechanically).

Survives iff zone-demeaned Spearman >= +0.12 AND within-zone
Spearman >= +0.15 in >= 2/3 zones AND median fast/slow shift
>= 0.35 s same sign in all zones + >= 5/7 matches.

Writes data/pooled/idsse_loop_tempo.pkl with --bank. Run:
  python3 scripts/loop_tempo_hold.py [--bank]
"""

import argparse
import math
import pickle
import statistics
import sys

sys.path.insert(0, ".")

MATCHES = ["J03WMX", "J03WN1", "J03WOH", "J03WOY", "J03WQQ", "J03WR9", "J03WPY"]


def _zone(x_m: float) -> str:
    return "def" if x_m < 35.0 else ("mid" if x_m < 70.0 else "att")


def _rank(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    for r, i in enumerate(order):
        ranks[i] = r + 1
    return ranks


def _pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
    vx = sum((a - mx) ** 2 for a in xs)
    vy = sum((b - my) ** 2 for b in ys)
    if vx == 0 or vy == 0:
        return 0.0
    return cov / math.sqrt(vx * vy)


def _spearman(xs, ys):
    return _pearson(_rank(xs), _rank(ys))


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
    null_hold = sum(
        1 for a, b, g in pairs if a["hold_s"] is None or b["hold_s"] is None
    )
    print(f"pairs with null hold: {null_hold} (dropped from tempo ranks)")
    out = []
    for a, b, gap in pairs:
        out.append(
            {
                "match": a["match"],
                "pass_idx_a": a["pass_idx"],
                "controlled_a": a["controlled"],
                "gap_s": round(gap, 2),
                "zone_a": _zone(a["recept_x_m"]),
                "hold_a": a["hold_s"],
                "hold_b": b["hold_s"],
                "hold_exit_a": a["hold_exit"],
            }
        )
    return [r for r in out if r["hold_a"] is not None and r["hold_b"] is not None]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", action="store_true")
    args = ap.parse_args()
    rows = build_pairs()
    ctl = [r for r in rows if r["controlled_a"]]
    turn = [r for r in rows if not r["controlled_a"]]
    g5c = [r for r in ctl if r["gap_s"] <= 5.0]
    g5t = [r for r in turn if r["gap_s"] <= 5.0]
    print(
        f"pairs={len(rows)} ctl={len(ctl)} turn={len(turn)} gap5ctl={len(g5c)} gap5turn={len(g5t)}"
    )
    # Zone-demeaned Spearman (zone medians of a.hold within ctl).
    zmed = {}
    for z in ("def", "mid", "att"):
        zs = sorted(r["hold_a"] for r in ctl if r["zone_a"] == z)
        zmed[z] = zs[len(zs) // 2]
    print(f"zone medians a.hold: {zmed}")
    for name, sub in (
        ("ctl", ctl),
        ("turn", turn),
        ("gap5ctl", g5c),
        ("gap5turn", g5t),
    ):
        xd = [r["hold_a"] - zmed[r["zone_a"]] for r in sub]
        yd = [r["hold_b"] - zmed[r["zone_a"]] for r in sub]
        print(
            f"{name}: n={len(sub)} demeaned-sp={round(_spearman(xd, yd), 3)} raw-sp={round(_spearman([r['hold_a'] for r in sub], [r['hold_b'] for r in sub]), 3)}"
        )
    for z in ("def", "mid", "att"):
        sub = [r for r in ctl if r["zone_a"] == z]
        print(
            f"zone {z}: n={len(sub)} sp={round(_spearman([r['hold_a'] for r in sub], [r['hold_b'] for r in sub]), 3)}"
        )
    for z in ("def", "mid", "att", "all"):
        sub = ctl if z == "all" else [r for r in ctl if r["zone_a"] == z]
        fast = [r["hold_b"] for r in sub if r["hold_a"] <= 3.0]
        slow = [r["hold_b"] for r in sub if r["hold_a"] > 3.0]
        if fast and slow:
            print(
                f"split {z}: fast-med={round(statistics.median(fast), 2)} slow-med={round(statistics.median(slow), 2)} d={round(statistics.median(slow) - statistics.median(fast), 2)} (n={len(fast)}/{len(slow)})"
            )
    signs = {}
    for m in MATCHES:
        sub = [r for r in ctl if r["match"] == m]
        if len(sub) > 5:
            signs[m] = round(
                _spearman([r["hold_a"] for r in sub], [r["hold_b"] for r in sub]), 3
            )
    print(f"per-match sp (ctl): {signs}")
    if args.bank:
        with open("data/pooled/idsse_loop_tempo.pkl", "wb") as f:
            pickle.dump(rows, f)
        print(f"banked {len(rows)} pairs -> data/pooled/idsse_loop_tempo.pkl")


if __name__ == "__main__":
    main()
