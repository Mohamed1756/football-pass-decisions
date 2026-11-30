# Pooled evidence: what the files are and what regenerates them

Three reproducibility classes — "regenerate from the loaders" below
means you could write a script, not that one is banked. Three
pool-writing commands exist in-repo (`scripts/label_retention.py`,
`scripts/label_choice_sets.py`, `scripts/label_360_choice_sets.py`).

- Reproducible by command: `idsse_retention_labeled.pkl` via
  `python3 scripts/label_retention.py`, `idsse_choice_sets_labeled.pkl`
  via `python3 scripts/label_choice_sets.py`, and
  `sb360_laliga_choice_sets.pkl` via `python3 scripts/label_360_choice_sets.py`.
  The IDSSE pair needs the 7 raw matches at `/tmp/idsse_raw` (HuggingFace
  `pysport/idsse-data`, re-downloadable; ~2 min each, 2.6 GB XML, not
  vendored); the 360 pool needs the 35 LaLiga match JSON pairs in
  `/tmp/sb360_1190` (StatsBomb Open Data, fetchable; ~460 MB, not
  vendored). Run on demand, not in CI.
  Retention re-ran 2026-11-20: 1,160/1,160 rows dict-identical,
  byte-identical (CPython 3.13.1, pickle protocol 4). Byte-identity is
  stack-conditional; content identity is the portable claim.
- Loader-startable but unscripted: the six `idsse_*` measurement pools,
  the three `skillcorner_*` pools, and `value_choice_by_passer.pkl`.
  Loaders exist in `src/io/` (plus the repo test fixtures' hand
  slices), but each pool also needs unbanked logic on top (team join +
  live-presser margins, drag-rematch extraction): no banking script is
  banked for any of them.
- Version drift (recorded 2026-11-27, not fixed): current opendata
  (post Sep-2026 dynamic-events-v3 refresh) yields 15,998 possession
  passes over the 20 matches vs 14,822 banked — uniform +7.3% across
  all matches at identical outcome mix (15.8% vs 16.0% fail), i.e. a
  repo re-cut, not a hidden filter. Banked pools stand as frozen
  snapshots; any re-bank from current raw takes new counts end to end.
- Frozen reference inputs: `frozen_five_leagues.pkl` — no StatsBomb
  360 loader exists here. Kept auditable by the counts and edge
  values printed below; LOLO pins the artifact, not a regenerable
  pipeline, so a 360 re-cut is impossible in-repo.

The scoring rule that bins everything (WC2022 edges) is the literal
`DECILE_EDGES_S` in `src/models/pressing/calibration.py`.

| File | n | Backs |
|---|---|---|
| `frozen_five_leagues.pkl` | 171,440 dicts by league (margin, rank, complete) | fig1 five curves, LOLO-monotone in every fold (52–138x refit gradients; endpoints d1 ≈0.20 men / 0.276 women, d10 ≤0.005). **Frozen 360 input: no loader in repo.** Counts: wc2022 41,561; euro2020 33,761; laliga 28,694; euro2024 34,617; wwc2023 32,807 |
| `skillcorner_frozen_live.pkl` | 14,814 ×2 (margin, outcome) | fig1 sixth line, first (heuristic) cut. Superseded by the targeted pool below |
| `skillcorner_targeted_frozen_live.pkl` | 14,822 ×2, targeted receivers | **Canonical broadcast pool.** Pooled-decile d1 0.245 frozen / 0.221 live (same shape, noisier tight top); supersedes heuristic version |
| `skillcorner_team_margins.pkl` | 14,822 live-presser margins keyed (match, side) → 13 clubs after the match_teams.json join (join pinned clean: 40 keys, 0 skipped, all 14,822 recovered; fig3 plots all 14,822 via `scripts/figures.py` regen gate) | fig3 team fingerprints (join match.json for names) |
| `skillcorner_holds_labeled.pkl` | 11,034 dict rows, 20 A-League matches (SkillCorner open broadcast, 10 Hz, same raw as the choice sets): per-reception hold from meet frame to next possession row start (same-team = pass exit, other-team = loss; 12 cut with no next row). Banked by `scripts/label_broadcast_holds.py`. | Gate-1 broadcast replication: mid fastest (2.90 s vs 3.00 def / 3.20 att); pass exits dominate (0.72–0.79); overall median 3.0 s. Pinned in `test_broadcast_holds`. |
| `idsse_ball_flights.pkl` | 2,246 (t, dist) segments | Coulomb wins short-window fit (RMSE 0.035 m) |
| `idsse_reception_speeds.pkl` | 1,128 (dist, v0, t_true) | Drag rematch grid (Coulomb-22 wins) |
| `idsse_rematch_656.pkl` | ndarray (656, 3) of (dist, v0, t_true) — not a list of tuples like its siblings | Same grid, post-cleaning subset |
| `idsse_measured_all_1160.pkl` | 1,160 (margin, outcome) | Full measured pool (canonical; pooled-decile d1 0.40 → d10 0.01) |
| `idsse_measured_live.pkl` | 673 (margin, outcome) | First-3-matches cut cited in earlier drafts |
| `idsse_pooled7.pkl` | 631 (margin, outcome) | Same, alternate cut; kept for audit |
| `value_choice_by_passer.pkl` | 124 passers: name → [n, rank0_choices, value_choices, completions, total_outlets] (51 with n≥5 drive the null: rank-0 choice 0.00–0.25, completion 0.60–1.00, value/completion corr 0.02) | Value-added null |
| `idsse_retention_labeled.pkl` | 1,160 dict rows: match/target/passer keys, margin, t_ball, cushion, marking, controlled, recept x/y, delta press+compact, pre press+sep-vel, hold duration+exit. 659 controlled, 1,159 with full −5 s, all with +3 s. Only `pre_*` nullable (1 row, incomplete −5 s track; profile pinned in `test_pool_none_profile_pinned`). Banked by `scripts/label_retention.py` from 7 raw matches (HuggingFace `pysport/idsse-data`, re-downloadable). Keys: `recept_x_m`, `recept_y_m`, `delta_press_m`, `delta_compact_m`, `pre_press_m`, `pre_sep_vel`, `hold_s`, `hold_exit` | Gates 4–5 + freeze + attempt: shifted exp wins (NLL 782.6 vs null 793.3); structure press −0.83 / compact −0.72; hold median 2.16 s; pre-freeze press 5.5–7.2 |
| `idsse_presser_arrival_audit.pkl` | 1,160 dict rows: match/start_frame join keys (identical set to the retention pool), predicted t_press (live_pressers + measured flight, same call as `label_retention.py`), observed presser arrival at three contest radii (2 m: 441 closed; 1 m: 241; 0.5 m: 125). Residual pred-obs median +0.353 / +0.193 / +0.100 s — halves with radius, so the 2 m yardstick was mostly radius artifact; point-extrapolated bias ≈ 0. Re-banked with 1 m/0.5 m columns by `scripts/audit_presser_arrival.py --bank`. Pinned in `test_presser_arrival_audit` | Slice -1 baseline, slice 2 step 0 yardstick correction |
| `idsse_presser_runs.pkl` | 2,320 dict rows (2 nearest opponents x 1,160 receptions): 0-2 s position traces (51 frames at 25 Hz) with v0, dist-to-intercept, missing/spike counts, truncated flag. Zero truncated, zero missing; 10 spiked runs (72 frames). Banked by `scripts/label_presser_runs.py --bank`. Pinned in `test_presser_runs` | Slice 0 extraction pool for the t_press measurement plan; slice 1 fits the sprint profile on completes |
| `idsse_presser_profile.pkl` | 2,320 dict rows: per-run closing measurements (c0, sustained peak, t_peak, effective accel, stratum) with the intercept joined from the retention pool. Still a_eff 0.55 / moving 0.32, cap p95 6.08 (unobserved); 20% c0<0. Falsifier verdict REJECT, banked by `scripts/fit_presser_profile.py --bank`. Pinned in `test_presser_profile` | Slice 1 output; radius sweep + latency fit next, swap decision at slice 3 |
| `idsse_presser_latency.pkl` | 1,160 dict rows: per-reception turn-in onset for the model's pick (movers only), anticipation/reason flags. 1,116 movers, 44 stationary (floor kept); 871 already-oriented (reaction-only, unobserved), 58 turn-ins median 0.380 s, 183 unoriented. Banked by `scripts/fit_presser_latency.py --bank`. Pinned in `test_presser_latency` | Slice 2 output; 0.25 s floor roughly confirmed, swap decision at slice 3 |
| `idsse_presser_swap_margins.pkl` | Per-config margins (BASE/MEAS-A/MEAS-B) for all 1,160 receptions: match/start/complete keys + margin + t_press. Banked by `scripts/swap_presser_config.py --bank`. Pinned in `test_presser_swap` | Slice 3 adjudication pool: RETAIN — measured accel breaks shape and worsens residual; flips < 1% |
| `idsse_presser_individual.pkl` | 191 per-defender rows (match-scoped pids): n, median closing peak/accel, IQR. 51 eligible (n>=15); eligible median range 0.87-4.25 vs median IQR 2.95. SURVIVED separation; Level-2 LOO earns raw pass. Banked by `scripts/profile_presser_individual.py --bank`. Pinned in `test_presser_individual` | Attribution Level 1: individuals separate; role/system confound untested |
| `idsse_presser_loo.pkl` + `idsse_presser_loo_defenders.pkl` | 12,609 per-(reception × opponent) rows + 215 per-defender rows: LOO deltas, binding flags. 178 eligible; spread 0.240, permutation p=0.385 → KILL. Banked by `scripts/lockout_presser_loo.py --bank`. Pinned in `test_presser_loo` | Attribution Level 2: lockout pooled; running styles differ, value doesn't |
| `idsse_loop_regret.pkl` | 1,152 linked-pair rows: R_a, n_viable_b, best_margin_b, gap, zone, controlled_a. No negative regrets; 655 controlled / 497 turnover. Nulled: n_viable 0.038/0.133, best-margin 0.194/0.407 but 4/7 matches. Banked by `scripts/loop_regret_affordance.py --bank`. Pinned in `test_loop_regret` | Loop Track 5 negative; regret dies at receipt, Gate-2 stays single-freeze |
| `idsse_loop_marking.pkl` | 1,152 linked-pair rows: marking_a, pre_press_b, gap, zone, controlled_a. Zero sentinels; 655 controlled / 497 turnover. SURVIVED: ctl +0.245, gap5ctl +0.547, all zones/matches positive. Banked by `scripts/loop_marking_press.py --bank`. Pinned in `test_loop_marking` | Loop Track 3 positive; marking persists into next freeze — follow-up DONE: conditioned table in freeze.md |
| `idsse_loop_tempo.pkl` | 1,152 linked-pair rows: hold_a/b, gap, zone, controlled_a, exit. Zero null holds; zone medians reproduce pinned fit (2.56/2.24/2.68). Nulled: demeaned Spearman 0.044, within-zone best 0.091, split moves def only. Banked by `scripts/loop_tempo_hold.py --bank`. Pinned in `test_loop_tempo` | Loop Track 4 negative; hold timing independent given zone |
| `idsse_loop_turnover.pkl` | 1,152 linked-pair rows: flip flag, control/cushion/rank0/nviable at next freeze. 497 turnovers (157 flips / 340 same-team). Killed as a difference: control band 0.13-0.24, flip load \|D\|=0.040; pooled turn load clears (0.160) but not gap5 (0.089). Banked by `scripts/loop_turnover_gradient.py --bank`. Pinned in `test_loop_turnover` | Loop Track 7 audit: failures mirror successes; scrambles excepted, described |
| `sb360_laliga_choice_sets.pkl` | 28,255 dict rows, 35 matches (LaLiga 2020/21 open data): per-freeze in-frame choice sets with frozen margins, chosen outlet by nearest-to-end (verify_ok 63%, p50 4.0 m), value per viable outlet with territory attack sign (89 cells kept, 51 ambiguous dropped). Open-play only: set-piece executions excluded at the loader, pass_kind tagged per row (Recovery 951 at 0.093 fail, Interception 121 at 0.132; 6.4% fail overall, 1,803 rows). Banked by `scripts/label_360_choice_sets.py`; needs the two raw JSON kinds per match (~460 MB total). Re-banked 2026-11-26 after the outcome-vocabulary fix (success-only 26,906 superseded; exact arithmetic 26,906 + 1,803 − 454). | Gate-2 scale test: load gradient 0.45 → 0.13 monotone; set-size top-2 0.653 → 0.652 on ≥3 outlets (mechanical mass 132 rows); chosen rank-0 0.413, matching the 0.41–0.44 headline; value-rank-0 0.340 vs margin-rank-0 0.405 (identity does not replicate); linear beats value-Luce OOS (−27,369 vs −28,764) |
| `skillcorner_choice_sets_labeled.pkl` | 15,951 dict rows, 20 A-League matches (SkillCorner open broadcast, 10 Hz): per-freeze full choice sets (all 10 teammates, in-vision), provider targeted receiver as ground-truth choice (no nearest-to-end guessing), frozen margins, meet_lag_frames telemetry per row (31% unmet in 4 s), passer identity per row (`passer`, `passer_team`, `passer_id`; 41 fallback rows lack ids). Banked by `scripts/label_broadcast_choice_sets.py`; needs raw tracking + events per match in `/tmp/sk_raw/<id>` (fetch via `scripts/fetch_skillcorner.py`, ~1.8 GB total). | Gate-2 broadcast test: rank-0 choice 0.107 (uniform 1/10 — the 0.41–0.44 headline was a set-size artifact); top-2 0.367 vs 0.20 uniform; choice gradient monotone 0.044 (rank 0) → 0.413 (rank 6+); unmet balls fail 0.345 vs met 0.077; passer-trait null holds (192 passers n>=20). Pinned in `test_broadcast_choice_sets`. |
Superseded cuts are marked, not deleted: early notes cite their numbers.

## Figure provenance

Figs 3 and 8–12 are generated by `scripts/figures.py` from pinned test
constants, and `pytest tests/test_figures_match_banked.py` (plus
`python3 scripts/figures.py check`) fails on any drift: change a pin,
rerun the builders, commit the SVGs, same task. The rest are frozen:
`fig1_decile_curves.png` plots the frozen-edge table `reproduce.py`
prints for the five 360 curves; its broadcast sixth line is the
superseded heuristic cut (`skillcorner_frozen_live.pkl`, n=14,814,
frozen-edge d1 1946/8642 = 0.225), kept as published — the canonical
targeted cut (n=14,822, d1 1948/8645 = 0.225) agrees to ≤0.003 across
deciles (1e-4 at d1, max 0.0029 at d9), so the plotted line stands. `fig5`,
`fig6`, `fig7` are hand-built SVGs/PNGs from the commits named in git
history (`cef4edf` started fig1 as a tracked SVG; `4b7aeef` rendered the
PNG; `f843448` added fig7). Uneditable without the source data + a plotting
script: to change a figure, rebuild it from the pool it cites and bank the
script in `scripts/` in the same task. Until then, captions describe
what is plotted, not what a rerun would plot.
## Binning rule, stated once

Headline gradient figures (arrival.md, fig1) use **pooled deciles**:
each pool is split into its own tenths, so d1 always holds that pool's
tightest 10%. Cross-pool comparison on common ground uses **frozen
WC2022 edges** (`DECILE_EDGES_S`): the same absolute margin, whatever
share of each pool falls in it. `scripts/reproduce.py` prints the
frozen-edge table (portable seconds); the headlines print the pooled
table (portable shape). Both binnings, both labeled — never one
presented as the other.

## Joins: what survives

Cross-league arrival comparisons survive: one measurement (360 frozen
shape), one edge set, both binnings labeled. Every IDSSE↔360 level
transfer fails; only ordering transfers.

| Comparison | Join needed | Verdict |
|---|---|---|
| rank-0 choice 0.41–0.44 (360, in-frame sets) vs 0.00–0.25 (IDSSE, full-pitch, 8.7 outlets/pass) | common choice-set definition | Not joinable from banked pools. Uniform baselines differ mechanically (~1/3 360 per the calibration analysis, unverifiable from banked rows which lack set sizes, vs 1/8.7 IDSSE); IDSSE passers sit below uniform, 360 above. Unidentified until set definitions match. |
| control levels (IDSSE n=1,160) on 360 margins | touch labels on 360 (don't exist) | Forbidden by retention.md, enforced by `run_outlet`'s source flag. Ordering-only on 360. |
| 360 decile edges on IDSSE margins | same-n, both binnings labeled | Survives as labeled comparison (`reproduce.py` prints it). `run_outlet`'s risk field is out-of-scale on measured inputs (see pipeline docstring). |
| "passers complete 60–100%" vs control 0.43–0.71 | complete × controlled join | Joinable: P(control \| complete) = 0.596, pinned in test_retention_fit. Prose mixing the labels uses the join. |
| loop +0.10 vs claimed conditioning | previous-controlled filter | r → 0.017; the published number is not the claimed estimand (freeze.md). |
| resolution ΔS vs hold | next-event timing | 65% window overlap; see resolution.md (Q6). |

## Selection, stated once

The IDSSE 1,160 denominators are short-pass-selected by construction:
`_reception_point` takes the first ball position within 2 m inside 1 s
of flight, so banked t_ball tops out at 1.00 s (~21 m). Retention and
hold fits inherit that truncation alongside arrival.
## Monitoring / recalibration triggers

Every gate note promises recalibration on post-deployment sets. This
is the spec that promise points at. On any new pool recompute:
(a) rank-0 choice share, (b) frozen-edge d1 incompletion rate,
(c) control rate. Alert thresholds (operational choices, not derived):
rank-0 share shifts >0.05 absolute, d1 rate shifts >0.03 absolute,
control rate outside the banked match-clustered 95% CI. Crossing a
threshold means refit before trusting levels; ordering claims survive
threshold breaches unless the monotone shape itself breaks (see LOLO).
Pre-deployment Goodhart testing is impossible by construction — no
pool exists of passers optimizing this instrument — so the caveat
stays prose until the first post-deployment pool lands. No monitor
script is banked: it gets written against that pool, not this one.
