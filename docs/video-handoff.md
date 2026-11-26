# Broadcast video path: vendor handoff

Status: tested instrumentation, not a findings pipeline. Every number below was measured; the open items name what would change that.

## What exists and works

| stage | module | contract in → out | proven by |
|---|---|---|---|
| frames | `src/io/broadcast_frames.py` | MP4 → `(index, t_s, rgb24)` with PTS-authoritative time | 1500/1500 real broadcast frames, monotonic PTS, exact count |
| registration | `src/video/geometry.py` | pixel correspondences → 3×3 H (RANSAC, seeded) | synthetic exact recovery; real annotated frames med 0.80x bar (23/30 fittable) |
| pitch map | `src/video/pitch_template.py` | named FIFA markings, canonical 105×68 | hand-computed goldens |
| tracklets | `src/video/tracklets.py` | timestamped detections → 10 Hz segments + per-sample error | real TRACAB (13,200) med 0.08–0.15 m at 1–2 px; SNMOT real motion, 100% coverage |
| freeze | `src/io/broadcast_video.py` | tracklets + ball → `PressingActor` + measured/frozen + `time_source` | synthetic freeze scores both arrival paths |
| detection | `src/video/detection.py` | white-mask Hough + grass gate | hand goldens; real broadcast med 5 lines/frame |

## Tolerances (measured, not assumed)

- Arrival ordering survives ≤0.5 m positional noise (rank-0 0.948, d1 drift −0.018; breaks at 1.0 m). Exceed it and ranks compress, starting with the tight tail.
- Tracklet velocity needs ±1 live samples; edges read (0,0) by convention.
- Gaps >1 s split tracklets; no interpolation across them, ever.
- Unusable input degrades to absence (`pitch_valid=False`, omitted ids), never to a fake zero. Count omissions downstream.

## How a vendor plugs in

Provide, per freeze: `{provider_id: tracklets}` (canonical meters, 10 Hz, with per-point error), a team map, ball tracklets, and the event timestamp. Call `load_freeze` → `split_sides` → `arrival_margin` (measured where the ball was seen, frozen otherwise; `time_source` travels with the row). No model change, no refit, no new dependency.

## Open (explicitly not claimed)

1. **Line detection on broadcast pixels.** Classical white-mask Hough drowns (med 90 px off annotated lines: boards, not markings). Needs a learned segmenter (torch + weights + provenance — a dependency-law decision, not taken).
2. **Per-game H at scale.** Validated per annotated frame; the seed-correspondence step for unannotated games is manual (~6 points per camera view) or a future tracker.
3. **Predicted-vs-provider 4b.** Blocked on paired video+tracks; synthetic (TRACAB) and annotated (SN-Calibration) stand in.
4. **No synthetic number enters any default.** The 0.5 m tolerance cites the tracking degrade only (see `arrival.md` open priors).
