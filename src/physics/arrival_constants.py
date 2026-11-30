"""
Arrival-race physics constants (single source; import, never redefine).

Values are assumed profiles, not measurements: each comment names the
external source for the concept and states what was assumed. Fitted
quantities live in src/models/pressing/calibration.py instead.
"""

from __future__ import annotations

# Assumed simple visual-reaction floor (conventional 200-300 ms athlete
# range; no paper claims this exact value). Retained as
# measured-supported: IDSSE turn-in median 0.38 s (n=58 turners;
# 871 already-oriented with reaction-only latency unobserved, 44
# stationary keep the floor; `idsse_presser_latency.pkl`). Swap test
# confirms the 0.25 floor jointly predicts point-arrival about right.
HUMAN_REACTION_FLOOR_S: float = 0.25

# Receiver first-touch latency. Time-to-control concept from
# Spearman et al. 2017 (Hudl SSAC: physics-based pass probabilities,
# lambda ~4.3/s control rate); 0.45 s is assumed, not their fit.
RECEIVER_FIRST_TOUCH_LATENCY_S: float = 0.45

# Kinematic ball mechanics & turf friction parameters
# Assumed strike for a professional driven ground pass (~79 km/h).
# Ball-surface interaction is regulated (FIFA Quality Programme for
# Football Turf, Test Manual I); rolling-friction treatment follows the
# Coulomb simplification, cf. the drag-model alternative in Spearman
# et al. 2017. mu_roll ~ 0.25 assumed, not measured here.
PASS_GROUND_INITIAL_SPEED_MS: float = 22.0
PASS_TURF_ROLLING_DECELERATION_MSS: float = 2.45

# Presser sprint acceleration profile. Force-velocity profiling method from
# Morin et al. (2016, simple field method for sprint F-v-P; extended in
# Samozino et al. 2021, Scand J Med Sci Sports). 3.5 m/s^2 burst and
# 8.5 m/s cap are assumed team-sport values, not a measured cohort —
# rejected as a description of the consumed population (nearest-two
# effective accel 0.55/0.32, cap p95 6.08 unobserved;
# `idsse_presser_profile.pkl`), but RETAINED: the measured replacement
# (pooled median 0.37) breaks the pinned gradient shape and moves the
# 0.5 m residual away from 0 (0.256 vs 0.100; `test_presser_swap`).
# Individuals separate underneath it (51 eligible defenders, median
# closing-peak range 0.87-4.25 vs median within-defender IQR 2.95;
# `idsse_presser_individual.pkl`, `test_presser_individual`): the
# pooled capacity model stands, per-defender attribution earns a
# Level-2 LOO pass. Role/system confound untested (needs raw rosters).
# Capacity model for the race, not a behavior average.
PRESSER_MAX_BURST_ACCEL_MSS: float = 3.5
PRESSER_SPRINT_MAX_SPEED_MS: float = 8.5
