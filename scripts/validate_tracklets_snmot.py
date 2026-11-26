"""Resample SNMOT ground-truth tracklets: real movement, real occlusions.

Pixel-space check of the temporal machinery (identity H, errors in px).
Ground-truth identities with seeded pixel jitter, resampled to 10 Hz,
compared against the noise-free resample (noise response, isolated)
and against interpolated truth (baseline motion nonlinearity,
descriptive). New information over the TRACAB synthetic-camera run:
real broadcast occlusion gap patterns (ids vanish and return) and real
athlete nonlinearity. Association stays vendor territory: gt identities
are perfect association, det.txt is measured for recall only.

Pulls seqinfo/gt/det for one game (~1 MB) via range requests to /tmp;
never the image payloads. Run:
python3 scripts/validate_tracklets_snmot.py [--game SNMOT-116]
"""

import argparse
import math
import struct
import subprocess
import sys
import tempfile
import zlib

sys.path.insert(0, ".")

import numpy as np

from src.io.snmot import histories, read_detections, read_ground_truth, read_seqinfo
from src.video.tracklets import Detection, resample_track

ZIP_URL = (
    "https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023/resolve/main/test.zip"
)
SIGMAS_PX = (0.0, 0.5, 1.0, 2.0, 5.0)
SEED = 20261126


def _cdn_url() -> tuple[str, int]:
    out = subprocess.run(
        ["curl", "-s", "-D", "-", "-o", "/dev/null", ZIP_URL],
        capture_output=True,
        check=True,
        text=True,
    )
    final = ""
    size = 0
    for line in out.stdout.splitlines():
        if line.lower().startswith("location:"):
            final = line.split(":", 1)[1].strip()
        if line.lower().startswith("x-linked-size:"):
            size = int(line.split(":")[1].strip())
    if not final or size <= 0:
        raise ValueError("could not resolve CDN URL and size")
    return final, size


def _range(url: str, start: int, end: int) -> bytes:
    out = subprocess.run(
        ["curl", "-s", "-r", f"{start}-{end}", "-o", "-", url],
        capture_output=True,
        check=True,
    )
    return out.stdout


def _central_dir(url: str, total: int) -> dict:
    base = max(0, total - 4200000)
    tail = _range(url, base, total - 1)
    loc = tail.rfind(b"PK\x06\x07")
    if loc < 0:
        raise ValueError("no zip64 locator in tail")
    e64off = struct.unpack("<Q", tail[loc + 8 : loc + 16])[0]
    rec = tail[e64off - base : e64off - base + 56]
    n = struct.unpack("<Q", rec[32:40])[0]
    cdsize = struct.unpack("<Q", rec[40:48])[0]
    cdoff = struct.unpack("<Q", rec[48:56])[0]
    cd = _range(url, cdoff, cdoff + cdsize - 1)
    entries = {}
    i = 0
    while i + 46 <= len(cd):
        if cd[i : i + 4] != b"PK\x01\x02":
            break
        nl, el, cl = struct.unpack("<HHH", cd[i + 28 : i + 34])
        comp = struct.unpack("<H", cd[i + 10 : i + 12])[0]
        cs = struct.unpack("<I", cd[i + 24 : i + 28])[0]
        off = struct.unpack("<I", cd[i + 42 : i + 46])[0]
        name = cd[i + 46 : i + 46 + nl].decode()
        if off == 0xFFFFFFFF:
            ex = cd[i + 46 + nl : i + 46 + nl + el]
            j = 0
            while j + 4 <= len(ex):
                tag, sz = struct.unpack("<HH", ex[j : j + 4])
                if tag == 1:
                    vals = struct.unpack("<" + "Q" * (sz // 8), ex[j + 4 : j + 4 + sz])
                    k = 0
                    if cs == 0xFFFFFFFF:
                        cs = vals[k]
                        k += 1
                    if off == 0xFFFFFFFF and k < len(vals):
                        off = vals[k]
                j += 4 + sz
        entries[name] = (off, cs, comp)
        i += 46 + nl + el + cl
    assert len(entries) == n, f"{len(entries)} != {n}"
    return entries


def _fetch_member(url: str, off: int, csize: int, comp: int) -> bytes:
    raw = _range(url, off, off + csize + 512)
    assert raw[:4] == b"PK\x03\x04"
    nl, el = struct.unpack("<HH", raw[26:30])
    data = raw[30 + nl + el : 30 + nl + el + csize]
    if comp == 8:
        decomp = zlib.decompressobj(-15)
        out = decomp.decompress(data) + decomp.flush()
        return out
    return data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="SNMOT-116")
    args = ap.parse_args()
    url, total = _cdn_url()
    print(f"archive: {total} bytes")
    entries = _central_dir(url, total)
    game_files = sorted(k for k in entries if f"/{args.game}/" in k)
    print(f"{args.game}: {len(game_files)} entries")
    tmp = tempfile.mkdtemp(prefix="snmot_")
    paths = {}
    for member in (
        f"test/{args.game}/seqinfo.ini",
        f"test/{args.game}/gt/gt.txt",
        f"test/{args.game}/det/det.txt",
    ):
        off, cs, comp = entries[member]
        dest = f"{tmp}/{member.split('/')[-1]}"
        with open(dest, "wb") as f:
            f.write(_fetch_member(url, off, cs, comp))
        paths[member.split("/")[-2] if "gt" in member or "det" in member else "seq"] = (
            dest
        )
    seq = read_seqinfo(paths["seq"])
    print(
        f"clip: {seq.width_px}x{seq.height_px} {seq.frame_rate_hz}Hz x{seq.seq_length}"
    )
    gt = read_ground_truth(paths["gt"])
    det = read_detections(paths["det"])
    print(f"gt rows: {len(gt)}, det rows: {len(det)}")
    hist = histories(gt, seq.frame_rate_hz)
    print(f"ids: {len(hist)}")

    det_by_frame: dict = {}
    for r in det:
        det_by_frame.setdefault(r.frame, []).append((r.cx_px, r.cy_px))
    gt_by_frame: dict = {}
    for r in gt:
        gt_by_frame.setdefault(r.frame, []).append((r.cx_px, r.cy_px))
    matched = fp = 0
    for f, boxes in gt_by_frame.items():
        ds = det_by_frame.get(f, [])
        for gx, gy in boxes:
            if any(math.dist((gx, gy), (dx, dy)) <= 30.0 for dx, dy in ds):
                matched += 1
        fp += sum(
            1
            for dx, dy in ds
            if all(math.dist((gx, gy), (dx, dy)) > 30.0 for gx, gy in boxes)
        )
    n_gt = sum(len(v) for v in gt_by_frame.values())
    print(
        f"det recall@30px: {matched}/{n_gt}={matched / max(n_gt, 1):.3f} fp/frame: {fp / max(len(gt_by_frame), 1):.2f}"
    )

    unit: dict = {}
    rng = np.random.default_rng(SEED)
    for pid in sorted(hist):
        for k in range(len(hist[pid])):
            unit[(pid, k)] = (float(rng.normal()), float(rng.normal()))
    ident = np.eye(3)
    clean: dict = {}
    for pid in sorted(hist):
        pts = hist[pid]
        dets = [Detection(t, x, y) for t, x, y in pts]
        flat = [p for s in resample_track(dets, ident) for p in s]
        clean[pid] = {(p.t_s, p.x_m, p.y_m) for p in flat}
    gaps = sum(
        1 for pid in hist for a, b in zip(hist[pid], hist[pid][1:]) if b[0] - a[0] > 1.0
    )
    print(f"natural gaps >1s: {gaps}")
    hold = []
    for pid in sorted(hist):
        pts = hist[pid]
        kept = [q for k, q in enumerate(pts) if k % 2 == 0]
        dropped = [q for k, q in enumerate(pts) if k % 2 == 1]
        flat = [
            p
            for s in resample_track([Detection(t, x, y) for t, x, y in kept], ident)
            for p in s
        ]
        for t, x, y in dropped:
            near = [p for p in flat if abs(p.t_s - t) <= 0.02]
            if near:
                hold.append(min(math.dist((p.x_m, p.y_m), (x, y)) for p in near))
    hold.sort()
    if hold:
        print(f"holdout interp error: med {hold[len(hold) // 2]:.3f}px n={len(hold)}")
    for sig in SIGMAS_PX:
        errs = []
        covered = 0
        expected = 0
        for pid in sorted(hist):
            pts = hist[pid]
            dets = [
                Detection(t, x + unit[(pid, k)][0] * sig, y + unit[(pid, k)][1] * sig)
                for k, (t, x, y) in enumerate(pts)
            ]
            for seg in resample_track(dets, ident):
                for p in seg:
                    key = next(
                        ((t, x, y) for t, x, y in clean[pid] if abs(t - p.t_s) < 1e-9),
                        None,
                    )
                    if key is None:
                        continue
                    expected += 1
                    errs.append(math.dist((p.x_m, p.y_m), (key[1], key[2])))
                    covered += 1
        errs.sort()
        med = errs[len(errs) // 2] if errs else float("nan")
        p90 = errs[int(0.9 * len(errs))] if errs else float("nan")
        print(
            f"  px {sig:3.1f} | med {med:.3f} p90 {p90:.3f} n={len(errs)} cov={covered}/{expected}"
        )


if __name__ == "__main__":
    main()
