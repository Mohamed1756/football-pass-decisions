"""Registration acceptance on annotated broadcast frames (SN-Calibration).

Three tiers, separated on purpose:
T1 H isolation: annotated polyline crossings -> template coords ->
  robust H -> reprojected template lines vs annotated vertices (L2
  point-to-line, their metric family). No detector involved.
T2 detection only: our Hough lines vs annotated polylines, pixel
  distance. No names, no H. Descriptive.
T3 end to end: our intersections matched to annotated crossings by
  proximity -> named template coords -> H -> same metric as T1.
  Association heuristic is the weak link, stated.

Bars: T1 and T3 median <=0.5 m (the project-wide tolerance). T2
reported in px (scale varies by view). Coverage (frames with >=4
matches) reported, not gated: gaps are the instrument's normal state.

Run: python3 scripts/validate_registration_calib.py /tmp/calib_pairs
"""

import glob
import json
import math
import os
import subprocess
import sys

sys.path.insert(0, ".")

import numpy as np

from src.video.detection import detect_lines, line_intersections
from src.video.geometry import apply_homography, robust_homography
from src.video.pitch_template import SEGMENTS, seg_intersection

SKIP_PREFIXES = ("Goal", "Line unknown")


def usable(name: str) -> bool:
    return name in SEGMENTS and not name.startswith(SKIP_PREFIXES)


def load_pair(path: str) -> tuple:
    img = path
    out = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            img,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
        timeout=120.0,
    ).stdout
    n = len(out) // 3
    w = int(math.sqrt(n * 16 / 9))
    h = n // w
    arr = np.frombuffer(out, dtype=np.uint8).reshape(h, w, 3).copy()
    with open(os.path.splitext(path)[0] + ".json") as f:
        ann = json.load(f)
    return arr, ann, w, h


def template_point(a: str, b: str):
    return seg_intersection(SEGMENTS[a], SEGMENTS[b])


def junctions(ann: dict, w: int, h: int, tol_px: float = 5.0) -> dict:
    """(name_a, name_b) -> pixel T-junction: endpoint of one marking on another.

    Observed paint meeting paint — no extension, no amplification (the
    extension variant put a box corner 600px off on frame 0). Partial
    annotation yields fewer correspondences; the count is the finding.
    """
    lines = {}
    for name, pts in ann.items():
        if not usable(name):
            continue
        lines[name] = [(p["x"] * w, p["y"] * h) for p in pts]
    out = {}
    for a in sorted(lines):
        for b in sorted(lines):
            if a >= b:
                continue
            for p in (lines[a][0], lines[a][-1]):
                if _pt_poly_dist(p[0], p[1], lines[b]) <= tol_px:
                    out.setdefault((a, b), p)
            for p in (lines[b][0], lines[b][-1]):
                if _pt_poly_dist(p[0], p[1], lines[a]) <= tol_px:
                    out.setdefault((a, b), p)
    return out


def _pt_seg_dist(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    dx, dy = bx - ax, by - ay
    n2 = dx * dx + dy * dy
    if n2 < 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / n2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _pt_poly_dist(px: float, py: float, pts: list) -> float:
    return min(
        _pt_seg_dist(px, py, ax, ay, bx, by) for (ax, ay), (bx, by) in zip(pts, pts[1:])
    )


def reproj_error(h: np.ndarray, ann: dict, w: int, hgt: int) -> list:
    """Min L2 point-to-segment over reprojected template segments."""
    segs = []
    for name, pts in SEGMENTS.items():
        if usable(name):
            segs.extend(
                (apply_homography(h, *a), apply_homography(h, *b))
                for a, b in zip(pts, pts[1:])
            )
    errs = []
    for name, pts in ann.items():
        if not usable(name):
            continue
        for p in pts:
            x, y = p["x"] * w, p["y"] * hgt
            errs.append(
                min(
                    abs((by - ay) * x - (bx - ax) * y + bx * ay - by * ax)
                    / (math.hypot(bx - ax, by - ay) or 1e-9)
                    for (ax, ay), (bx, by) in segs
                )
            )
    return errs


def main() -> None:
    d = sys.argv[1] if len(sys.argv) > 1 else "/tmp/calib_pairs"
    files = sorted(glob.glob(os.path.join(d, "*.jpg")))
    print(f"frames: {len(files)}")
    t1, t2, t3, cov = [], [], [], 0
    scales = []
    for f in files:
        img, ann, w, h = load_pair(f)
        cross = junctions(ann, w, h)
        pairs = [
            (cross[k], template_point(*k))
            for k in cross
            if template_point(*k) is not None
        ]
        if len(pairs) >= 4:
            try:
                hh, _ = robust_homography(
                    [p for p, _ in pairs], [t for _, t in pairs], seed=7
                )
                t1.extend(reproj_error(hh, ann, w, h))
                hi = np.linalg.inv(hh)
                q0 = apply_homography(hi, 52.5, 34.0)
                q1 = apply_homography(hi, 53.0, 34.0)
                scales.append(math.dist(q0, q1))
            except (ValueError, np.linalg.LinAlgError):
                pass
        lines = detect_lines(img)
        segs = []
        for rho, theta in lines:
            dx, dy = math.cos(theta), math.sin(theta)
            nx, ny = -dy, dx
            segs.append(
                ((rho * nx, rho * ny), (rho * nx + dx * 2000, rho * ny + dy * 2000))
            )
        annotated = []
        for name, pts in ann.items():
            if usable(name):
                annotated.extend([(p["x"] * w, p["y"] * h) for p in pts])
        for (ax, ay), (bx, by) in segs:
            dd = [
                abs((by - ay) * x - (bx - ax) * y + bx * ay - by * ax)
                / (math.hypot(bx - ax, by - ay) or 1e-9)
                for x, y in annotated
            ]
            if dd:
                t2.append(min(dd))
        ours = {
            (round(x, 1), round(y, 1)): (x, y)
            for x, y in line_intersections(lines, w, h)
        }
        matched = []
        for (an, bn), (ax, ay) in cross.items():
            tp = template_point(an, bn)
            if tp is None:
                continue
            best = min(
                ours.values(), key=lambda q: math.dist((ax, ay), q), default=None
            )
            if best is not None and math.dist((ax, ay), best) <= 15.0:
                matched.append((best, tp))
        if len(matched) >= 4:
            cov += 1
            try:
                h3, _ = robust_homography(
                    [p for p, _ in matched], [t for _, t in matched], seed=7
                )
                t3.extend(reproj_error(h3, ann, w, h))
            except ValueError:
                pass
    for name, vals, unit in (
        ("T1 H-isolated", t1, "px"),
        ("T2 detection", t2, "px"),
        ("T3 end-to-end", t3, "px"),
    ):
        if vals:
            vals.sort()
            print(
                f"{name}: med {vals[len(vals) // 2]:.2f}{unit} p90 {vals[int(0.9 * len(vals))]:.2f}{unit} n={len(vals)}"
            )
        else:
            print(f"{name}: no data")
    if scales and t1:
        s = sorted(scales)[len(scales) // 2]
        t1s = sorted(t1)
        print(
            f"scale: med {s:.1f}px per 0.5m; T1 med {t1s[len(t1s) // 2] / s:.2f}x bar ({sum(1 for v in t1 if v <= s)}/{len(t1)} within)"
        )
    print(f"T1 frames: {len(scales)}/{len(files)} with >=4 correspondences")
    print(f"coverage: {cov}/{len(files)} frames with >=4 matches")


if __name__ == "__main__":
    main()
