"""Loop Track 7: failures mirror successes (audit sprint).

Uncontrolled pairs (Y_turn=497) split by roster intersection into
team-flips (T(a) & T(b) empty) vs same-team continuations. Two-bin
gradients at freeze b (control by cushion median split; choice-load
by viable-size split) vs the 655 controlled-pair baseline.
Zero raw: flip is relative (outlet_pids overlap only).

Survives iff either gradient differs by |D| >= 0.15, directionally
replicated gap5, >= 5/7 matches. Bar frozen; exact two-proportion
MDE from observed base rates printed as context.

Writes data/pooled/idsse_loop_turnover.pkl with --bank. Run:
  python3 scripts/loop_turnover_gradient.py [--bank]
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
    cs = pickle.load(open("data/pooled/idsse_choice_sets_labeled.pkl", "rb"))
    csm = {(r["match"], r["pass_idx"], r["target_id"]): r for r in cs}
    assert len(csm) == 1160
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
    out = []
    for a, b, gap in pairs:
        ca = csm[(a["match"], a["pass_idx"], a["target_id"])]
        cb = csm[(b["match"], b["pass_idx"], b["target_id"])]
        ta = set(ca["outlet_pids"]) | {ca["target_id"]}
        tb = set(cb["outlet_pids"]) | {cb["target_id"]}
        out.append(
            {
                "match": a["match"],
                "pass_idx_a": a["pass_idx"],
                "controlled_a": a["controlled"],
                "gap_s": round(gap, 2),
                "flip": len(ta & tb) == 0,
                "controlled_b": b["controlled"],
                "cushion_b": b["cushion_s"],
                "rank0_b": cb["chosen_rank"] == 0,
                "nviable_b": cb["n_viable"],
            }
        )
    return out


def control_grad(rows, med):
    hi = [r for r in rows if r["cushion_b"] > med]
    lo = [r for r in rows if r["cushion_b"] <= med]
    if not hi or not lo:
        return None
    return sum(1 for r in hi if r["controlled_b"]) / len(hi) - sum(
        1 for r in lo if r["controlled_b"]
    ) / len(lo)


def load_grad(rows):
    hi = [r for r in rows if r["nviable_b"] <= 7]
    lo = [r for r in rows if r["nviable_b"] >= 10]
    if not hi or not lo:
        return None
    return sum(1 for r in hi if r["rank0_b"]) / len(hi) - sum(
        1 for r in lo if r["rank0_b"]
    ) / len(lo)


def mde_two_prop(p, n1, n2):
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return 2.8 * se


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", action="store_true")
    args = ap.parse_args()
    rows = build_pairs()
    ctl = [r for r in rows if r["controlled_a"]]
    turn = [r for r in rows if not r["controlled_a"]]
    flip = [r for r in turn if r["flip"]]
    same = [r for r in turn if not r["flip"]]
    print(
        f"pairs={len(rows)} ctl={len(ctl)} turn={len(turn)} flip={len(flip)} same={len(same)}"
    )
    med = statistics.median(r["cushion_b"] for r in rows)
    print(f"pooled cushion median={med:.3f}")
    for name, sub in (("ctl", ctl), ("turn", turn), ("flip", flip), ("same", same)):
        print(
            f"{name}: n={len(sub)} dctrl={control_grad(sub, med)} dload={load_grad(sub)}"
        )
    g5c = [r for r in ctl if r["gap_s"] <= 5.0]
    g5t = [r for r in turn if r["gap_s"] <= 5.0]
    g5f = [r for r in g5t if r["flip"]]
    print(f"gap5: ctl dctrl={control_grad(g5c, med)} dload={load_grad(g5c)}")
    print(f"gap5: turn dctrl={control_grad(g5t, med)} dload={load_grad(g5t)}")
    print(
        f"gap5: flip dctrl={control_grad(g5f, med)} dload={load_grad(g5f)} (n={len(g5f)})"
    )
    signs = {}
    for m in MATCHES:
        c = [r for r in ctl if r["match"] == m]
        t = [r for r in turn if r["match"] == m]
        if len(c) > 5 and len(t) > 5:
            dc, dt = control_grad(c, med), control_grad(t, med)
            lc, lt = load_grad(c), load_grad(t)
            signs[m] = (
                round(abs(dt - dc), 3) if None not in (dt, dc) else None,
                round(abs(lt - lc), 3) if None not in (lt, lc) else None,
            )
    print(f"per-match |D| (ctrl, load) turn-vs-ctl: {signs}")
    # Frozen-bar adjudication inputs.
    for lname, glab, gfn in (
        ("ctrl", "dctrl", control_grad),
        ("load", "dload", load_grad),
    ):
        base = gfn(ctl, med) if lname == "ctrl" else gfn(ctl)
        tv = gfn(turn, med) if lname == "ctrl" else gfn(turn)
        fv = gfn(flip, med) if lname == "ctrl" else gfn(flip)
        print(
            f"{lname}: ctl={base:.3f} turn={tv:.3f} flip={fv:.3f} |D_turn|={abs(tv - base):.3f} |D_flip|={abs(fv - base):.3f}"
        )
    # Derived MDE context (frozen 0.15 bar stands regardless).
    pctl = sum(1 for r in ctl if r["controlled_b"]) / len(ctl)
    print(
        f"derived MDE context: base control rate={pctl:.3f} turn-vs-ctl={mde_two_prop(pctl, len(turn), len(ctl)):.3f} flip-vs-ctl={mde_two_prop(pctl, len(flip), len(ctl)):.3f}"
    )
    if args.bank:
        with open("data/pooled/idsse_loop_turnover.pkl", "wb") as f:
            pickle.dump(rows, f)
        print(f"banked {len(rows)} pairs -> data/pooled/idsse_loop_turnover.pkl")


if __name__ == "__main__":
    main()
