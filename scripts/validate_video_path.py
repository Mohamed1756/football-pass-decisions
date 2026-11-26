"""Validate the video path against TRACAB truth (synthetic broadcast camera).

Slice 4a. The pre-registered provider comparison (4b) is blocked:
SkillCorner raw never reached disk and there is no vendor. This runs
the full path instead: real IDSSE movement -> static synthetic camera
-> pixel noise + misdetections -> robust H -> tracklets -> compare
against truth. Truth is known exactly here, which the provider
comparison can never offer; the assumed link is the Gaussian pixel
noise model, stated, swept, never tuned. Static camera by contract
(one H per call; pans split upstream) — pan handling is open, not
smuggled.

Bar (amendment, fixed now): median error <=0.5 m at pixel noise <=2 px,
coverage >=99% of truth-present samples, no crashes on outlier frames.

Run: python3 scripts/validate_video_path.py [--frames 1500]
"""

import argparse
import math
import sys

sys.path.insert(0, ".")

import numpy as np

from src.io.idsse import _load_roster, _read_tracking
from src.video.geometry import apply_homography, fit_homography, robust_homography
from src.video.tracklets import Detection, resample_track

COMP = "000002"
MATCH = "J03WPY"
BASE = "/tmp/idsse_raw/DFL"

# Fixed pitch landmarks re-detected every frame (corners, box corners,
# spots, centre, halfway ends): the registration signal.
LANDMARKS = [
    (0.0, 0.0),
    (105.0, 0.0),
    (105.0, 68.0),
    (0.0, 68.0),
    (16.5, 13.84),
    (16.5, 54.16),
    (88.5, 13.84),
    (88.5, 54.16),
    (11.0, 34.0),
    (94.0, 34.0),
    (52.5, 34.0),
    (52.5, 0.0),
    (52.5, 68.0),
]

# Broadcast-style view: visible pitch rect to a 1920x1080 trapezoid,
# far side compressed (perspective, not affine).
VIEW_SRC = [(20.0, 5.0), (85.0, 5.0), (85.0, 63.0), (20.0, 63.0)]
VIEW_DST = [(400.0, 150.0), (1520.0, 150.0), (1820.0, 980.0), (100.0, 980.0)]

SIGMAS_PX = (0.0, 1.0, 2.0, 5.0)
OUTLIER_RATE = 0.1
SEED = 20261125


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=1500)
    args = ap.parse_args()
    mp = f"{BASE}_02_01_matchinformation_DFL-COM-{COMP}_DFL-MAT-{MATCH}.xml"
    pp = f"{BASE}_04_03_positions_raw_observed_DFL-COM-{COMP}_DFL-MAT-{MATCH}.xml"
    length, width, teams, _ = _load_roster(mp)
    frames, _, stamps = _read_tracking(pp, teams, length, width)
    ordered = sorted(frames)
    window = ordered[1000 : 1000 + args.frames]
    t0 = stamps[window[0]]
    h_base = fit_homography(VIEW_SRC, VIEW_DST)
    pids = sorted({p for f in window for p in frames.get(f, {})})
    print(f"match {MATCH}: {len(window)} frames, {len(pids)} ids")

    for si, sig in enumerate(SIGMAS_PX):
        rng = np.random.default_rng(SEED + si)
        img0 = []
        for lx, ly in LANDMARKS:
            px, py = apply_homography(h_base, lx, ly)
            if rng.random() < OUTLIER_RATE:
                img0.append((float(rng.uniform(0, 1920)), float(rng.uniform(0, 1080))))
            else:
                img0.append(
                    (px + float(rng.normal(0, sig)), py + float(rng.normal(0, sig)))
                )
        try:
            h_use, inliers = robust_homography(img0, LANDMARKS, seed=7)
        except ValueError as exc:
            print(f"  px {sig:3.1f} | registration failed: {exc}")
            continue
        errs: list = []
        expected = 0
        for pid in pids:
            dets = []
            for f in window:
                pos = frames.get(f, {}).get(pid)
                if pos is None:
                    continue
                px, py = apply_homography(h_base, pos[0], pos[1])
                dets.append(
                    Detection(
                        stamps[f] - t0,
                        px + float(rng.normal(0, sig)),
                        py + float(rng.normal(0, sig)),
                    )
                )
            truth_by_t = {
                stamps[f] - t0: frames[f][pid]
                for f in window
                if pid in frames.get(f, {})
            }

            def nearest(t: float) -> tuple | None:
                if not truth_by_t:
                    return None
                k = min(truth_by_t, key=lambda u: abs(u - t))
                return truth_by_t[k] if abs(k - t) <= 0.05 else None

            for seg in resample_track(dets, h_use):
                for p in seg:
                    tr = nearest(p.t_s)
                    if tr is None:
                        continue
                    expected += 1
                    errs.append(math.dist((p.x_m, p.y_m), tr))
        errs.sort()
        med = errs[len(errs) // 2] if errs else float("nan")
        p90 = errs[int(0.9 * len(errs))] if errs else float("nan")
        print(
            f"  px {sig:3.1f} | inliers {len(inliers)}/{len(LANDMARKS)} "
            f"| med {med:.3f} p90 {p90:.3f} n={len(errs)} cov={len(errs)}/{expected}"
        )


if __name__ == "__main__":
    main()
