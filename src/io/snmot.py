"""SoccerNet MOT loader: gt/det/seqinfo to time-ordered pixel histories.

Thin MOTChallenge-format reader (frame,id,x,y,w,h,conf,-1,-1,-1).
Box centers are the sighting positions; identities come from gt only
(det rows carry -1). Timestamps are (frame - 1) / fps: frame 1 is t=0,
matching the clip start. No tracking, no fitting — parsing only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class SNMOTBox:
    """One row: 1-based frame, optional identity, pixel center, confidence."""

    frame: int
    track_id: Optional[int]
    cx_px: float
    cy_px: float
    conf: float


@dataclass(frozen=True)
class SNMOTSeqInfo:
    """Clip facts from seqinfo.ini."""

    name: str
    frame_rate_hz: float
    width_px: int
    height_px: int
    seq_length: int


def _parse_rows(path: str, want_ids: bool) -> List[SNMOTBox]:
    out = []
    with open(path) as f:
        for ln, line in enumerate(f, 1):
            parts = line.strip().split(",")
            if len(parts) < 7:
                raise ValueError(f"{path}:{ln}: short MOT row")
            frame = int(float(parts[0]))
            tid = int(float(parts[1]))
            x, y, w, h = (float(parts[i]) for i in range(2, 6))
            conf = float(parts[6])
            out.append(
                SNMOTBox(
                    frame, tid if want_ids else None, x + w / 2.0, y + h / 2.0, conf
                )
            )
    return out


def read_ground_truth(path: str) -> List[SNMOTBox]:
    """gt.txt: identities kept."""
    return _parse_rows(path, True)


def read_detections(path: str) -> List[SNMOTBox]:
    """det.txt: public detections, identities dropped (-1 stays None)."""
    return _parse_rows(path, False)


def read_seqinfo(path: str) -> SNMOTSeqInfo:
    """seqinfo.ini: clip facts. Fails loudly on missing keys."""
    vals: Dict[str, str] = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if "=" in line and not line.startswith("["):
                k, v = line.split("=", 1)
                vals[k.strip()] = v.strip()
    try:
        return SNMOTSeqInfo(
            name=vals["name"],
            frame_rate_hz=float(vals["frameRate"]),
            width_px=int(vals["imWidth"]),
            height_px=int(vals["imHeight"]),
            seq_length=int(vals["seqLength"]),
        )
    except (KeyError, ValueError) as exc:
        raise ValueError(f"unreadable seqinfo {path}: {exc}") from exc


def histories(
    rows: Sequence[SNMOTBox], frame_rate_hz: float
) -> Dict[int, List[Tuple[float, float, float]]]:
    """Identity -> time-ordered (t_s, cx_px, cy_px). Unidentified rows dropped."""
    if frame_rate_hz <= 0:
        raise ValueError(f"frame rate must be positive, got {frame_rate_hz}")
    out: Dict[int, List[Tuple[float, float, float]]] = {}
    for r in rows:
        if r.track_id is None:
            continue
        out.setdefault(r.track_id, []).append(
            ((r.frame - 1) / frame_rate_hz, r.cx_px, r.cy_px)
        )
    if not out:
        raise ValueError("no identified rows to build histories from")
    for v in out.values():
        v.sort()
    return out
