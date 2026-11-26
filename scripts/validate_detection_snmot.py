"""Line detection on real broadcast frames (SNMOT-116 stride subset).

No H, no annotations here: this measures the detector alone — lines
found per frame, intersections, runtime — on real pixels with real
occlusions, stripes, and compression. End-to-end registration waits on
annotated correspondences (calibration set, unchecked).

Run: python3 scripts/validate_detection_snmot.py /tmp/snmot116
"""

import glob
import os
import statistics
import subprocess
import sys
import time

sys.path.insert(0, ".")

import numpy as np

from src.video.detection import detect_lines, line_intersections, white_mask


def load_jpg(path: str, w: int = 1920, h: int = 1080) -> np.ndarray:
    """Single JPEG to RGB array via the stage-1 decoder binary. No new deps."""
    out = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            path,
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
    assert len(out) == w * h * 3, f"{path}: {len(out)} bytes"
    return np.frombuffer(out, dtype=np.uint8).reshape(h, w, 3).copy()


def main() -> None:
    d = sys.argv[1] if len(sys.argv) > 1 else "/tmp/snmot116"
    files = sorted(glob.glob(os.path.join(d, "*.jpg")))
    print(f"frames: {len(files)}")
    rows = []
    for f in files:
        img = load_jpg(f)
        h, w = img.shape[:2]
        t0 = time.perf_counter()
        lines = detect_lines(img)
        dt = time.perf_counter() - t0
        pts = line_intersections(lines, w, h)
        frac = white_mask(img).mean()
        rows.append((os.path.basename(f), len(lines), len(pts), frac, dt))
        print(
            f"  {os.path.basename(f)} lines={len(lines)} pts={len(pts)} white={frac:.3f} {dt:.1f}s"
        )
    ns = [r[1] for r in rows]
    ps = [r[2] for r in rows]
    print(
        f"lines med {statistics.median(ns):.0f} p10 {sorted(ns)[len(ns) // 10]} max {max(ns)}"
    )
    print(
        f"pts med {statistics.median(ps):.0f} max {max(ps)} zero-pt frames {sum(1 for p in ps if p == 0)}/{len(ps)}"
    )
    print(f"mean {statistics.fmean(r[4] for r in rows):.1f}s/frame")


if __name__ == "__main__":
    main()
