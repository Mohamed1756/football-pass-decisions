"""Loop Track 5: margin regret -> next-freeze affordance (slice 1).

R_a = max(margins_a) - chosen_margin_a vs next n_viable_b and M*_b.
Shared contract (docs/loop-bets.md): pair index on the 1,159
non-null-pre rows, corpse constants reproduced first, primary on
655 controlled pairs + 225 gap5ctl, mandatory turnover splits.

Survives iff |r| >= 0.12 ctl AND >= 0.19 gap5ctl, consistent sign in
>= 5/7 matches and all three zones. Else bank the negative.

Writes data/pooled/idsse_loop_regret.pkl with --bank. Run:
  python3 scripts/loop_regret_affordance.py [--bank]
"""

import argparse
import math
import pickle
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
    cs = pickle.load(open("data/pooled/idsse_choice_sets_labeled.pkl", "rb"))
    csm = {(r["match"], r["pass_idx"], r["target_id"]): r for r in cs}
    assert len(csm) == 1160
    base = [r for r in ret if r["pre_press_m"] is not None]
    assert len(base) == 1159
    # Corpse reproduction: same index must recover the nulled constants.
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
    ctl = [p for p in pairs if p[0]["controlled"]]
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
        ca = csm[(a["match"], a["pass_idx"], a["target_id"])]
        cb = csm[(b["match"], b["pass_idx"], b["target_id"])]
        ra = max(ca["margins"]) - ca["chosen_margin"]
        out.append(
            {
                "match": a["match"],
                "pass_idx_a": a["pass_idx"],
                "controlled_a": a["controlled"],
                "gap_s": round(gap, 2),
                "zone_a": _zone(a["recept_x_m"]),
                "regret_a": round(ra, 3),
                "n_viable_b": cb["n_viable"],
                "best_margin_b": round(max(cb["margins"]), 3),
            }
        )
    return out


def corr_report(rows, label):
    ra = [r["regret_a"] for r in rows]
    nv = [r["n_viable_b"] for r in rows]
    bm = [r["best_margin_b"] for r in rows]
    out = {
        "n": len(rows),
        "spearman_nv": round(_spearman(ra, nv), 3),
        "pearson_nv": round(_pearson(ra, nv), 3),
        "spearman_bm": round(_spearman(ra, bm), 3),
        "pearson_bm": round(_pearson(ra, bm), 3),
    }
    print(
        f"{label}: n={out['n']} sp_nv={out['spearman_nv']} pe_nv={out['pearson_nv']} "
        f"sp_bm={out['spearman_bm']} pe_bm={out['pearson_bm']}"
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", action="store_true")
    args = ap.parse_args()
    rows = build_pairs()
    neg = [r for r in rows if r["regret_a"] < 0]
    print(f"pairs={len(rows)} negative-regret rows={len(neg)}")
    ctl = [r for r in rows if r["controlled_a"]]
    turn = [r for r in rows if not r["controlled_a"]]
    g5c = [r for r in ctl if r["gap_s"] <= 5.0]
    g5t = [r for r in turn if r["gap_s"] <= 5.0]
    print(f"ctl={len(ctl)} turn={len(turn)} gap5ctl={len(g5c)} gap5turn={len(g5t)}")
    corr_report(ctl, "ctl")
    corr_report(turn, "turn")
    corr_report(g5c, "gap5ctl")
    corr_report(g5t, "gap5turn")
    signs = {}
    for m in MATCHES:
        sub = [r for r in ctl if r["match"] == m]
        if len(sub) > 5:
            signs[m] = (
                round(
                    _spearman(
                        [r["regret_a"] for r in sub], [r["n_viable_b"] for r in sub]
                    ),
                    3,
                ),
                round(
                    _spearman(
                        [r["regret_a"] for r in sub], [r["best_margin_b"] for r in sub]
                    ),
                    3,
                ),
            )
    print(f"per-match (sp_nv, sp_bm) ctl: {signs}")
    for z in ("def", "mid", "att"):
        sub = [r for r in ctl if r["zone_a"] == z]
        if len(sub) > 5:
            print(
                f"zone {z}: n={len(sub)} sp_nv={round(_spearman([r['regret_a'] for r in sub], [r['n_viable_b'] for r in sub]), 3)} "
                f"sp_bm={round(_spearman([r['regret_a'] for r in sub], [r['best_margin_b'] for r in sub]), 3)}"
            )
    if args.bank:
        with open("data/pooled/idsse_loop_regret.pkl", "wb") as f:
            pickle.dump(rows, f)
        print(f"banked {len(rows)} pairs -> data/pooled/idsse_loop_regret.pkl")


if __name__ == "__main__":
    main()
