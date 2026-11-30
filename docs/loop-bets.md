# Loop bets: ranked falsifiable tracks for next-freeze carryover

Status: assignment brief + adjudication record. Slices funded below.
Verified 2026-11-30 against banked pools: all cited keys exist
(`n_viable`, `margins`, `chosen_margin`, `outlet_pids`, `reason`,
`latency_s`); choice⋈retention joins losslessly (1160∩1160); latency
keys match. Corrections from verification: (1) Track 7 mechanism —
uncontrolled rows are 414 completed + **87** incomplete (the 136 cited
is *total* incomplete, including 49 controlled); Y_turn = 497 pairs
stands. (2) Track 2 typo fixed (`a[\"latency_s\"]`).

## Ranked summary

Two-sided α = 0.05, 80%-power MDE |r| ≈ 2.80 / sqrt(Y − 3).
Base: 1,152 consecutive within-match pairs (1,159 non-null
`pre_press_m` rows across 7 IDSSE matches, ordered by `pass_idx`,
`gap_s = (b − a) / 25.0`).

| Rank | Track | Claim to break | Y_ctl / Y_turn / Y_gap5,ctl / Y_gap5,turn | MDE (ctl / gap5,ctl) | Data price | Decision |
|---|---|---|---|---|---|---|
| 1 | 5 | Bad decisions end there | 655 / 497 / 225 / 227 | 0.109 / 0.185 | 0 MB raw (<1 s) | **RAN, NULLED** (`f7502cc`): n_viable 0.038/0.133; best-margin clears levels but 4/7 matches. Regret dies at receipt. |
| 2 | 3 | Marking resets | 655 / 497 / 225 / 227 | 0.109 / 0.185 | 0 MB raw (<1 s) | **RAN, SURVIVED** (`da28f11`): ctl +0.245, gap5ctl +0.547, all zones/matches positive. Marking persists. |
| 3 | 4 | Tempo is situational | 655 / 497 / 225 / 227 | 0.109 / 0.185 | 0 MB raw (<1 s) | **RAN, NULLED** (`8f35a9f`): demeaned 0.044, split moves def only. Hold independent given zone. |
| 4 | 7 | Failures mirror successes | 655 / 497 / 225 / 227 | 0.150 (Δ_grad, asserted) | 0 MB raw (400 MB for pitch ±1) | Hold (Audit — numbers corrected: 414 + 87, not 136) |
| 5 | 2 | Facing is per-pass | 655 / 497 / 225 / 227 | 0.109 (ΔP≈0.22, n1≈33) | 0 MB raw (<1 s) | Do not fund (n1=58 total) |
| 6 | 1 | Line-breakers buy room | ~430 / ~320 / ~150 / ~150 | 0.135 / 0.228 | 400 MB raw (~2 min) | Do not fund (raw + confound) |
| 7 | 6 | Defenses don't adapt | 655 / 497 / 225 / 227 | 0.109 / 0.185 | already pinned | **DISQUALIFIED (corpse)** |

## Shared reproduction & conditioning contract

1. Base pair index: load `idsse_retention_labeled.pkl` (1,160 rows), drop
   the single `pre_press_m is None` row, sort by `pass_idx` per match,
   pair consecutives with `gap_s`. Verify 1,152 pairs and exact
   reproduction of `test_formation_transition.py` constants
   (0.101 / 0.017 / 0.419 / 0.128) before the track statistic.
2. Primary estimand: E[Q_b | X_a, controlled_a | arrived_a | attempted_a]
   on Y_ctl = 655 previous-controlled pairs and Y_gap5,ctl = 225
   controlled gap_s ≤ 5.0 subset.
3. Mandatory turnover split: Y_turn = 497 previous-uncontrolled pairs
   and Y_gap5,turn = 227 uncontrolled gap_s ≤ 5.0 subset.
4. Possession-continuity tag (banked-only): join
   `idsse_choice_sets_labeled.pkl` on (match, pass_idx, target_id);
   T(r) = set(outlet_pids) ∪ {target_id}; same_team = bool(T(a) & T(b)).

## Track 5 — Bad decisions end there (FUNDED, Slice 1)

Hypothesis: passers take rank-0 margin only 21.6% (251/1,160) without
losing completion rate (r = 0.02 IDSSE, 0.101 broadcast) — they may
accept margin regret R_a = max(margins_a) − chosen_margin_a to reach a
receiver whose next freeze offers larger n_viable_b or safer M*_b =
max(margins_b). Or bad decisions compound (high R_a shrinks both).

Survives iff on Y_ctl = 655, Spearman or Pearson(R_a, n_viable_b or
M*_b) clears |r| ≥ 0.12 AND on Y_gap5,ctl = 225 clears |r| ≥ 0.19 with
consistent sign in ≥ 5/7 matches and all three zones, plus turnover
splits. Data: 0 MB raw — join of the two banked pools on
(match, pass_idx, target_id), zero drops. Margin regret (not value
regret: value needs raw + drops 223 rows).
Kill: |r| < 0.12 (or < 0.19 gap5) → bank negative
(`scripts/loop_regret_affordance.py`, `idsse_loop_regret.pkl`,
`tests/test_loop_regret.py`, verdict in choice.md). Consequence: regret
dies at receipt; Gate-2 scoring stays single-freeze.

## Track 3 — Marking resets (FUNDED, Slice 2)

Hypothesis: reception-instant proximity a[marking_dist_m] (no +3 s
window contamination, unlike delta_press_m with 65% overlap + Oldham
reversion) persists into b[pre_press_m].
Survives iff on Y_ctl = 655, Pearson r ≥ +0.15 AND on Y_gap5,ctl = 225
r ≥ +0.20, positive (r > +0.10) inside every zone and in ≥ 5/7 matches,
plus turnover splits. Data: 0 MB raw — single file, both non-null on
all pairs. marking_dist_m used as banked (teammates included, no second
convention); zone persistence controlled by within-zone requirement.
Kill: r < +0.15 / +0.20 or within-zone collapse → bank negative
(`scripts/loop_marking_press.py`, `idsse_loop_marking.pkl`,
`tests/test_loop_marking.py`, verdict in freeze.md). Consequence:
marking resets during hold; pre_press_m doesn't condition on it.

## Track 4 — Tempo is situational (Hold, Reserve)

Hold duration a[hold_s] → b[hold_s] beyond zone baselines
(def 2.56 / mid 2.24 / att 2.68 controlled medians). Spearman (mean
6.74 s contaminated by 61 annotation tails to 783 s) + median-split
diagnostic (fast ≤ 3.0 s vs slow). gap_s ≤ 5.0 secondary (truncates
hold mechanically). Survives iff zone-demeaned Spearman ≥ +0.12,
within-zone ≥ +0.15 in ≥ 2/3 zones, AND median shift ≥ 0.35 s same sign
all zones + ≥ 5/7 matches, plus splits. Kill → bank negative
(`scripts/loop_tempo_hold.py`, `idsse_loop_tempo.pkl`,
`tests/test_loop_tempo.py`, verdict in attempt.md).

## Track 7 — Failures mirror successes (Hold, Audit)

Uncontrolled pairs (Y_turn = 497: 414 completed-but-uncontrolled + 87
incomplete; 4 match-final rows have no successor) split by roster
intersection into true team-flips (T(a) & T(b) empty) vs same-team
continuations. Powered two-bin gradients at freeze b (deciles too
sparse at ~5.8 incompletions/bin): control gradient ΔP(control_b by
cushion median split) and choice-load gradient ΔP(rank0_b by viable
size split). Survives iff either gradient differs by |Δ| ≥ 0.15 vs the
655 controlled baseline, directionally replicated gap5, ≥ 5/7 matches.
400 MB raw only if absolute pitch sign tabulated (drops 223 rows).
Kill → bank negative (`scripts/loop_turnover_gradient.py`,
`idsse_loop_turnover.pkl`, `tests/test_loop_turnover.py`, verdict in
retention.md).

## Track 2 — Facing is per-pass (Do not fund)

Turn-in at a → pre-orientation rate at b. Predictor sparsity kills it:
only 58/1,160 measured turn-ins (n1 ≈ 33 controlled, ≈ 11 gap5);
80% power needs |ΔP| ≥ 0.22. Correct decision is no slice.

## Track 1 — Line-breakers buy room (Do not fund)

Progression → next n_viable needs raw (attack_sign, drops 223 rows →
Y_ctl ≈ 430) and fights zone compression (mid 8.99 → att 7.93
n_viable). Highest price, confounded estimand. Correct decision is no
slice.

## Track 6 — Defenses don't adapt (DISQUALIFIED)

Already pinned in tests/test_formation_transition.py and freeze.md
(loop test nulled): all pairs r = +0.101, controlled r = +0.017,
gap5 uncontrolled r = +0.419 (phase-reset), gap5 controlled r = +0.128
(underpowered vs 0.185). Zero budget.

## Decision

Fund Slice 1 (Track 5: regret → next affordance; links the Gate-2
choice puzzle to Gate-0 state, <1 s, zero drops) then Slice 2
(Track 3: marking → next press; repairs the corpse's window
contamination, single file). Track 4 reserve. Rest unfunded.

## Scoreboard (adjudicated 2026-11-30, all on main)

| Track | Verdict | Commit | Gate note |
|---|---|---|---|
| 5 | NULLED — regret dies at receipt | `f7502cc` | choice.md |
| 3 | SURVIVED — marking persists (+0.245 / +0.547) | `da28f11` | freeze.md |
| 4 | NULLED — hold independent given zone | `8f35a9f` | attempt.md |
| 7 | KILLED AS A DIFFERENCE — failures mirror successes (control band 0.13–0.24; flip load \|D\| = 0.040; pooled turn-load clears but not gap5) | `b92c6e7` | retention.md |

Loop tally: three negatives, one positive. The only surviving
carryover is reception-instant marking → next-freeze press access.
Earned follow-up DONE: marking-conditioned pre_press table banked in
freeze.md, pinned in `test_marking_press_table`, printed by
`scripts/table_marking_press.py`. Read pre_press against the marking
row, not raw.
