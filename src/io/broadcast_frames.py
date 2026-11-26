"""Broadcast frames: container bytes to stamped RGB frames, stdlib only.

Top of the ingest pipeline and the only stage that touches untrusted
binary: MP4 parsing happens in a subprocess (a decoder crash kills a
pipe, not this process), never in-process. No new Python dependency:
ffprobe/ffmpeg via subprocess against a pinned system binary, recorded
in the sources row. Pixel output changes with the decoder version, so
probe and decode must run on the same binary.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
from dataclasses import dataclass
from typing import Iterator, List, Mapping, Sequence, Tuple

FFPROBE = "ffprobe"
FFMPEG = "ffmpeg"


@dataclass(frozen=True)
class StreamInfo:
    """Video stream facts the pipeline is allowed to trust."""

    width: int
    height: int
    field_order: str


def parse_pts_table(frames: Sequence[Mapping[str, object]]) -> List[float]:
    """Per-frame presentation seconds in decode order. Pure.

    Times pass through untouched (VFR preserved); frame-count
    arithmetic is forbidden here and everywhere downstream. A missing
    timestamp fails loudly — guessing time corrupts every velocity the
    pipeline will ever compute. Duplicates pass through as-is (repeat
    flag, not a fill); resampling owns what repeats mean.
    """
    out = []
    for f in frames:
        raw = f.get("pts_time", f.get("best_effort_timestamp_time"))
        if raw is None:
            raise ValueError("frame without pts_time: refusing to guess time")
        out.append(float(str(raw)))
    return out


def needs_deinterlace(field_order: str) -> bool:
    """Field-based content ghosts motion at double rate: refuse or filter."""
    return field_order in ("tt", "bb", "tb", "bt")


def video_filter(field_order: str, deinterlace: bool) -> list[str]:
    """yadif plan for field-based content. Pure policy: refuse or filter."""
    if needs_deinterlace(field_order):
        if not deinterlace:
            raise ValueError(
                f"interlaced ({field_order}): pass deinterlace=True to filter"
            )
        return ["yadif"]
    return []


def _probe(path: str, entries: str) -> dict[str, object]:
    proc = subprocess.run(
        [
            FFPROBE,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            entries,
            "-of",
            "json",
            path,
        ],
        capture_output=True,
        check=True,
        timeout=120.0,
    )
    out: dict[str, object] = json.loads(proc.stdout.decode("utf-8"))
    return out


def probe_stream(path: str) -> Tuple[StreamInfo, List[float]]:
    """Stream facts plus the full PTS table. Two ffprobe calls, one binary."""
    stream_list = _probe(path, "stream=width,height,field_order").get("streams", [])
    if not isinstance(stream_list, list) or not stream_list:
        raise ValueError(f"no video stream in {path}")
    first = stream_list[0]
    if not isinstance(first, dict):
        raise ValueError(f"unreadable stream table for {path}")
    info = StreamInfo(
        int(first["width"]),
        int(first["height"]),
        str(first.get("field_order", "unknown")),
    )
    frame_list = _probe(path, "frame=pts_time,best_effort_timestamp_time").get(
        "frames", []
    )
    if not isinstance(frame_list, list):
        raise ValueError(f"unreadable frame table for {path}")
    return info, parse_pts_table(frame_list)


def decode_frames(
    path: str,
    max_frames: int | None = None,
    timeout_s: float = 3600.0,
    max_bytes: int = 8 * 1024**3,
    deinterlace: bool = False,
) -> Iterator[Tuple[int, float, bytes]]:
    """Yield (index, t_s, rgb24 bytes) in decode order. Streaming.

    Timestamps come from the same binary's ffprobe pass, joined by
    decode order; a frame-count mismatch at the end fails loudly rather
    than shipping shifted time. Caps: container size, frame count, wall
    time (decompression bombs, runaway pipes). Interlaced input raises
    unless deinterlace=True (yadif). Magic check is smoke only: ftyp box
    first, nothing more claimed.
    """
    if os.path.getsize(path) > max_bytes:
        raise ValueError(f"container exceeds {max_bytes} bytes: refusing")
    with open(path, "rb") as f:
        if f.read(8)[4:8] != b"ftyp":
            raise ValueError("not an ftyp-first container: refusing")
    info, times = probe_stream(path)
    filt = video_filter(info.field_order, deinterlace)
    cmd = [FFMPEG, "-v", "error", "-nostdin", "-i", path]
    if filt:
        cmd += ["-vf", ",".join(filt)]
    cmd += ["-f", "rawvideo", "-pix_fmt", "rgb24", "-vsync", "0", "pipe:1"]
    proc = subprocess.Popen(
        cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    timer = threading.Timer(timeout_s, proc.kill)
    timer.start()
    try:
        size = info.width * info.height * 3
        index = 0
        while max_frames is None or index < max_frames:
            chunk = proc.stdout.read(size) if proc.stdout is not None else b""
            if not chunk:
                break
            if len(chunk) != size:
                raise ValueError(
                    f"truncated frame {index}: {len(chunk)} of {size} bytes"
                )
            if index >= len(times):
                raise ValueError(
                    f"decoded past probed table at frame {index}: refusing"
                )
            yield index, times[index], chunk
            index += 1
    finally:
        timer.cancel()
        if proc.stdout is not None:
            proc.stdout.close()
        proc.wait()
    if proc.returncode != 0:
        raise ValueError(f"ffmpeg exited {proc.returncode} on {path}")
    if max_frames is None and index != len(times):
        raise ValueError(
            f"decoded {index} frames, probed {len(times)}: time shifted, refusing"
        )
