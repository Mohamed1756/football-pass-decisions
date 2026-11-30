# Arrival Race

(Research note for Football Passing Chain — the mechanism behind the ranking.)

Safety of a receiving outlet as a physical race, not a distance heuristic.

`margin(j) = t_press(j) - t_ball(j)` — outlet `j` is viable iff margin > 0.
Both sides race to the ball-to-runner intercept.

- `t_ball`: ground-pass flight, dist = 22t − 1.225t² (22 m/s strike, Coulomb
  turf decel 2.45 m/s² — frozen-shape estimator, not physics; see Open
  priors for the tracking-data verdict). Returns inf past the ~98.8 m
  stopping distance: no-ball reads as trapped (−99), never as a slow ball.
- Intercept: bisection on the gap between receiver run and ball travel.
  Monotone horizon derived from the strike, t_hi = (v0 − 8.5) / a: ball must
  outrun any gated run or the gap can go non-monotone (dead ball, live
  runner returns inf, not a slow ball). Unclamped: the intercept is playable
  space, on or off the pitch. Receiver runs during prep; pressers frozen
  in the default snapshot convention (~1 m pro-receiver bias, documented
  not modeled; lifted by `live_pressers` with tracking velocities).
- `t_press`: sprint burst 3.5 m/s² to an 8.5 m/s cap; only the closing
  velocity component counts. Known facing prices the turn on the hip-pivot
  curve (aligned 0.15 s, full flip 0.70 s). Unknown facing pays the 0.25 s
  human reaction floor — no angle, no curve. Standing on the intercept still
  pays engagement latency (most dangerous geometry, never zero).
  `live_pressers` advances pressers by gated velocity over ball flight
  (mechanism tested, default off; 360 carries no velocities, so the
  calibration stays frozen).
- Inputs carry distrust: `gate_tracking_velocity` zeroes >8.5 m/s or flagged
  capped vectors and reports the gate. Invalid opponents are skipped, not scored.
- Receipt: 0.45 s first touch plus turn latency (0.25 s floor when unknown).
  `post_cushion_s` subtracts it from margin; gate 4 fits the
  cushion→control curve (`fitted_control_prob`), replacing the old
  assumed logistic.

## Deleted as unverifiable

- Lead cap + `lead_target`, post-receipt cushion threshold (tested, wired to
  nothing — same class as the multiplier), velocity-as-facing and
  ball-oriented facing fallbacks, `readiness_mult` and the execution penalty
  (scored nothing downstream), shield/exposed/unknown-facing multipliers,
  turn-while-sprinting overlap, defender role/task taxonomy, snapshot wrapper.
- Kept as provenance, not inputs: `facing_source` (pose vs floor) and `note`.
  They tell calibration which margins used measured orientation.

## Rank-space calibration (WC2022, 41,561 ground passes)

- Absolute frozen-shape seconds are inflated (standing starts both sides),
  so the honest unit is rank. Margin decile -> incompletion: 20.4% (bottom)
  to 0.2% (top), monotone across all 10 deciles, ~93x gradient
  (0.2044/0.0022 on n=41,561).
- Gradient holds within short/mid/long pass-length terciles: not a proxy.
- Passers choose the safest outlet ~44% of the time (0.414-0.440 across
  the five 360 leagues); failure rises with chosen rank (0.024 at rank 0
  to ~0.23 at rank 6+, WC2022 rank 7 pooled 0.235 on n=260).
- `src/models/pressing/calibration.py`: `rank_outlets`, `margin_decile`,
  `decile_risk`, `rank_risk`. Edges are sample-descriptive, not physics.
- Unscorable by construction: 740 recipient-less WC2022 passes (mostly
  failed), per the upstream calibration analysis — no 360 loader
  in-repo, so the drop is disclosed, not recomputable here.
  Selection bias toward structured balls; noted, not fixed.

## Replication (Euro2020 33,761 + LaLiga 28,694, frozen WC2022 bins)

- Euro2020: monotone 0.201 -> 0.004 (~49x). LaLiga: monotone 0.199 -> 0.003
  (~80x). Rank-0 failure 0.024 on all three datasets; rank curves rise
  to rank 6, rank-7+ tail noisy on small n — LaLiga rank 7 dips
  to 0.157 on n=210 before rank 9 spikes on n=8.
- Verdict: the gradient is not a tournament artifact. Bottom-decile rate
  pins at 0.20 on all three; top-decile floor varies 0.002-0.004.
  Finding stands; absolute seconds still uncalibrated (standing starts).

## Cross-pace replication (Euro 2024 34,617 + WWC 2023 32,807, frozen bins)

- Euro2024: monotone 0.214 -> 0.002 (~112x). Closest comparator to Euro2020;
  bins hold across tournaments four years apart. Rank-0 failure 0.020.
- WWC2023: monotone 0.273 -> 0.005 (~52x) but the whole curve shifts up:
  bottom decile 0.27 (vs 0.20 men), rank-0 failure 0.048 (vs 0.020-0.024).
  Global incompletion 0.102 vs ~0.05-0.06 men.
- Reading: rank ordering survives slower pace — the gradient is shape, not
  speed. Absolute levels shift: same frozen-shape margin fails ~2x more in
  the women's game. Pace narrows real cushions the snapshot can't see, so
  equal measured shape means less true safety. Rank transfers; seconds don't.
- Verdict: the method generalizes, the levels don't. Edges stay frozen
  within a fit (all five replications reuse the WC2022 bins); a slower
  environment takes a level multiplier instead (`decile_risk` pace_k,
  WWC ~1.5x), not shifted edges: endpoint-proxy refit shows WWC edges
  coincide with WC2022 while rates sit uniformly higher. The ordering
  instrument is pace-free. This replication is cross-sectional
  portability, not Goodhart immunity: five leagues of pre-instrument
  passing say nothing about passers optimizing the instrument once it
  ships — the monitoring triggers in pooled README are the drift
  contract, not this section.
## Leave-one-league-out (edges refit per fold, 171,440 passes)

- Edges refit as deciles of the other four leagues' margins, held-out
  league binned on them. All ten deciles monotone in every fold:

  held out   d1      d10     gradient   monotone
  euro2020   0.203   0.0039  52x        yes
  laliga     0.202   0.0022  93x        yes
  euro2024   0.217   0.0016  138x       yes
  wwc2023    0.276   0.0049  56x        yes
  wc2022     0.204   0.0034  60x        yes

- The WWC level shift persists under refit edges (d1 0.276), so the
  pace_k story is not an edge artifact. Pinned in
  test_pooled_evidence (exact endpoint counts, 5x monotone, d10 ≤ 0.005).
- Portable invariant is monotonicity plus endpoint levels (d1 ≈ 0.20
  men / 0.27 women, d10 ≤ 0.005), not the multiplier, which runs
  52–138x across folds. This is the strongest result in the project
  and it now has the leave-one-league-out it never had.

## Broadcast replication (20 A-League matches, n=14,822, targeted receivers)

- Sixth dataset, first with real outcomes at tracking scale (pooled
  deciles — each pool's own tenths; frozen-edge table in reproduce.py
  is the same pools on common ground, d1 0.225 there). Frozen d1
  0.245 to d10 0.020 (~12x), live d1 0.221 to d10 0.024 (~9x);
  monotone falling past the tight top (frozen from d3, live from d4),
  with d2-dip/d3-bump noise where the tightest bins overlap. Pooled
  margins banked in `data/pooled/skillcorner_targeted_frozen_live.pkl`
  (canonical; the heuristic `skillcorner_frozen_live.pkl` cut, n=14,814,
  is superseded but kept for the audit trail).
- Nearest-to-end recipient heuristic caused a U-shape on first scoring;
  intended targets fix it: recipient identity loads the gradient, not
  the geometry. Head-to-head on one match: the two methods pick the
  same receiver 2.5% of the time — the U-shape was misattribution, not
  geometry (first-cut d1 0.225 on frozen edges, n=14,814, kept in
  `skillcorner_frozen_live.pkl` for the audit trail). Base rate 16%
  (open league + broadcast noise) vs 5% elite — same shape, higher floor.
- Related work, independent convergence: Carrasquilla et al. (Univ. del
  Rosario 2026, Int J Sports Sci Coaching) define decision safety / OART
  over intended-target option sets on WC2022 360 and find recipient
  identity loads the gradient with small passer effects (ICC ~0.03-0.04,
  9.8% in the most heterogeneous decile). Same question family, different
  instrument (learned completion model vs arrival cushion); their low ICC
  corroborates our passer-trait null (corr ~0.01) without confirming it.

## Psychometric tried, not banked

Noisy-race form `P(fail|m) = logistic((τ−m)/σ)`, MLE on the 41,561
WC2022 rows (`scripts/fit_psychometric.py`, 2×2 Newton): τ = −0.07 s,
σ = 0.56 s. The threshold lands on the physical viability line —
the story's one confirmed prediction. The shape fails around it:
predictive NLL loses to the pinned decile lookup on WC2022 in-sample
and on all three held-out men leagues (Euro2020 −65, LaLiga −47,
Euro2024 −70 nats; gap sits on viable rows, not just the tail), and
the lower asymptote contradicts behavior directly (chosen
non-viable margins fail at 0.30–0.34 everywhere; the form predicts
~0.8+). Execution rescues balls the margin calls dead — or frozen
margins mismeasure tight balls, same thing: σ absorbs model error
worst where it matters. No banked function; `decile_risk` stays the
only risk lookup. Pace-constraint follow-up (universal τ, σ per
environment) not run — moot until the base form earns its slot.

## Open priors (fitted, not proven)

- Constant 22 m/s strike for all distances. Distance-band grid on the WC2022
  endpoint proxy (42,374 passes) prefers an unphysical inverted optimum
  (26/20/16 m/s short/mid/long); flat-speed sweep peaks at 14 m/s,
  unphysical for driven long balls. Outcome-fitting cannot identify strike
  speed (bands become sorting knobs), so no band model is adopted and the
  old ~0.2 s short-ball prior is cut; `pass_speed_ms` override stays for
  live tracking data (`src/io/metrica.py` measures per-pass peak ball
  speed, capped at 35 m/s shot-max against tracker spikes).
- Flight model blocks live speeds. Metrica Sample Game 1 (799 passes,
  measured peak ball speed median 12.4 m/s): Coulomb rolling friction
  at 2.45 m/s^2 strands ~12% of real completions past the stopping
  distance (t_ball inf, margin -99) with peak-v0 speeds. Quadratic-drag
  alternative (k ~ 0.044 fit on ball track, vs Spearman 0.0138) is finite
  everywhere but mistimes pass windows worse (no clean winner on n=797:
  both models near-linear over real windows, differing only in the noisy
  long-ball tail). IDSSE J03WPY reception points (n=157 measured,
  median v0 10.9 m/s over 12.8 m): 31% strand past Coulomb stopping
  distance. Resolution: on tracking data t_ball is observed
  (release-to-reception), not modeled.
- Drag rematch on 1,128 measured receptions (all 7 IDSSE matches):
  Coulomb-22 strands 0% at 0.38 s median error; Coulomb-measured strands
  18% at 0.56 s; combined (grid best a=0.0, k=0.005 — near-ballistic)
  strands 1% at 0.63 s. Coulomb-22 wins coverage and timing jointly,
  wrong physics and all. No flight model adopted; measured truth stands
- Presser sprint burst 3.5 m/s² to 8.5 m/s cap: rejected as a
  description of the consumed population. IDSSE nearest-two runs
  (n=2,320, `idsse_presser_profile.pkl`): median effective accel 0.55
  standstill / 0.32 moving, unanimous across all 7 per-match medians
  against the [2.5, 4.5] bar; sustained-peak p95 6.08 m/s, so the cap
  is unobserved in the 1 s short-pass window and stays assumed.
  Typical closers peak at 3.3 m/s — the population mixes committers
  and positioners (20% move away at the event). Radius sweep confirms
  the yardstick was the artifact: residual +0.353 / +0.193 / +0.100 s
  at 2 / 1 / 0.5 m (n=441/241/125), point-extrapolated bias ≈ 0.
  Turn-in latency (model's pick, movers, n=1,116): 871 already
  oriented, 58 turn-ins median 0.380 s, 44 stationary keep the floor.
  Swap adjudicated RETAIN (`test_presser_swap`, margins banked in
  `idsse_presser_swap_margins.pkl`): measured accel (pooled median
  0.37) breaks the pinned shape (d1 0.353 vs 0.397, d1-d4 monotone
  lost) and moves the 0.5 m residual away from 0 (0.256 vs 0.100);
  floor sensitivity (0.38) is worse still (0.386). Constants stay,
  relabeled measured-supported: capacity model for the race, not a
  behavior average. Per-defender attribution tried next (Level 1:
  individuals separate, 0.87–4.25 vs IQR 2.95) and killed at Level 2:
  leave-one-out lockout means do not spread beyond label-shuffling
  (permutation p = 0.385, 500 shuffles; `test_presser_loo`). Running
  styles differ; lockout value doesn't. Attribution stays pooled.
- 7-match measured pool (n=1,160, live pressers, observed times, pooled
  deciles): d1 0.40 falling to d10 0.01, monotone d1→d4 with a d5/d6
  bump (0.10/0.12 on n=116 each), then falling. Shape holds at
  2x the earlier n; still too weak to refit deciles on.
- Team fingerprints, first positive cut (SkillCorner 20 matches, targeted
  receivers, n=14,822, live pressers): execution spreads 2x — Melbourne
  City 0.110 and Western Sydney 0.111 base failure vs Macarthur 0.209
  and Western United 0.200. Decision spreads too: Brisbane attempts
  0.83 s median cushions vs Auckland 0.42 s. Tight-quintile failure
  (pressure execution) runs Perth 0.318 and Western Utd 0.302 vs City
  0.140 at the same tight shape. Base rate = execution, median margin =
  decision, tight-quintile = execution under pressure. City is the model
  on all three.
  Two-game Metrica gradient (G1+G2, n=864 reachable, joint intercept +
  live pressers + measured speed): d1 0.16 falling to d7 0.02 with a noisy
  tail (d8/d10 ~0.07-0.09, ~6 failures per bin — noise at this n). Shape
  consistent with frozen, too weak to refit on.
- Broadcast replication graduated to its own section above (pooled
  margins in `data/pooled/`); `pass_speed_ms` and `live_pressers` stay
  tested mechanisms awaiting a tracking-data refit.
- Video path status (unbanked, tier-1 context, changes nothing):
  registration (`src/video/geometry.py`, RANSAC + spread/residual gates)
  and tracklets (10 Hz, gap-split, per-sample error) verified on hand
  goldens; loader (`src/io/broadcast_video.py`) scores both arrival paths
  on synthetic freezes. Full-path error vs TRACAB truth via synthetic
  static camera (J03WPY, n=13,200): median 0.081/0.153/0.482 m at 1/2/5 px
  noise, 100% coverage, no crashes. Real-annotation H check
  (SN-Calibration, 30 frames, T-junction correspondences): 23/30 frames
  fittable, median 0.80x the 0.5 m bar (363/661 within) with a heavy tail
  (p90 3.8x) — passes, uncomfortably. Classical detection fails the same
  frames (median 90 px off annotated lines: boards, not markings), so
  end-to-end waits on the learned detector. Pixel noise assumed Gaussian
  (swept, never tuned); camera static by contract. Provider comparison
  blocked (SkillCorner raw absent, no vendor): the disagreement bound is
  unmeasured, so no synthetic number enters any default — the 0.5 m
  tolerance cites the tracking degrade only.
- Unknown-facing at 360 scale means every presser pays the floor.
- `outlet_value_fitted` (fitted control times forward progress):
  rank-0-by-value is the safest progressive ball under the gate-4 fit.
  The old assumed-logistic `outlet_value` is cut, not kept.
- Individual value-added fails as a trait on IDSSE
  (51 passers, n>=5, full-pitch choice sets averaging 8.7 outlets):
  rank-0 choice 0.00-0.25, value-choice vs completion corr 0.02.
  Passers complete 60-100% while almost never taking the model's safest
  outlet — they optimize something the margin doesn't see (receive-ability
  under specific marking, the next action, options the snapshot misses).
  Edge, stated plainly: every trait here conditions on attempting. When
  or whether to pass is unobserved — no event+tracking dataset records
  the ball not played. The instrument ranks outlets given an attempt;
  it cannot rank the decision to attempt. And the calibration assumes
  unobserved decision-making (rank-0 choice 0.41-0.44, no league
  pattern): hand this to a bench and passers optimize the margin, the
  behavior the rates were fit on changes, the rates drift. Recalibrate
  on post-deployment choice sets before trusting levels in production.
- 8 arrival-race constants (`arrival_constants.py`, plus hip-pivot, pitch
  and loader constants alongside), every one referenced. The old GK/CV
  video engine (match segmenter, gaze, cockpit) is not in this repo: the
  `last-full-system` tag points at a valuation-only commit without
  `src/cv/`, and the CV commits survive only as unreferenced objects.
  Nothing to recover by tag — treat any v2 video work as new, not kept.
