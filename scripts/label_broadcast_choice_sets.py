"""Bank per-pass full choice sets on SkillCorner broadcast tracking.

Raw prerequisite: the 20 A-League matches under /tmp/sk_raw/<id>/
(fetch via scripts/fetch_skillcorner.py). For each targeted ground pass
with target and ball tracked at the pass frame, scores every tracked
teammate as an outlet at the pass frame with frozen arrival margins,
ranks the provider-targeted choice with rank_outlets. No reception
gate: broadcast possession rows span dribble + pass (median meeting
lag 2.6 s on match 1874553), so the IDSSE 1 s rule would keep fast
balls only. Frozen convention throughout (velocities exist at 10 Hz
but the calibration comparison is frozen; opponent sets are in-vision
only). Run on demand, not in CI.

Passer exclusion: roster short names match event passer names, so a
unique name identifies the passer pid. On ambiguous or missing lookup
the nearest mate to the ball fills in. Chosen outlet is the provider
target (ground truth, not nearest-to-end) — the 360 misattribution
audit does not apply. Meeting lag (frames to first ball-within-2 m,
capped search +40) is banked per row as telemetry.
"""

import glob
import json
import math
import os
import pickle
import sys

sys.path.insert(0, ".")

from src.core.geometry import PitchPoint
from src.io.skillcorner import (
    _load_match_meta,
    _read_ball,
    _read_passes,
    _read_tracking,
)
from src.models.pressing.arrival import arrival_margin
from src.models.pressing.calibration import rank_outlets
from src.models.pressing.types import PressingActor

RAW_DIR = "/tmp/sk_raw"
POOL_PATH = "data/pooled/skillcorner_choice_sets_labeled.pkl"


def main() -> None:
    only = set(sys.argv[1:])
    rows = []
    for base in sorted(glob.glob(os.path.join(RAW_DIR, "*"))):
        mid = os.path.basename(base)
        if only and mid not in only:
            continue
        mp = os.path.join(base, f"{mid}_match.json")
        tp = os.path.join(base, "tracking.jsonl")
        ep = glob.glob(os.path.join(base, "*_dynamic_events.csv"))
        if not (os.path.exists(mp) and os.path.exists(tp) and ep):
            print(f"{mid}: missing files, skipped")
            continue
        ep = ep[0]
        length, width, teams = _load_match_meta(mp)
        frames = _read_tracking(tp, length, width)
        ball = _read_ball(tp, length, width)
        passes = _read_passes(ep, length, width)
        names: dict = {}

        for p in json.load(open(mp)).get("players", []):
            pid = str(p.get("player_id", p.get("id", "")))
            nm = p.get("name") or p.get("short_name", "")
            names[pid] = nm
        rev: dict = {}
        for pid, nm in names.items():
            rev.setdefault(nm, []).append(pid)
        kept = fallback = degenerate = 0
        for p in passes:
            # No reception gate: broadcast possession rows span dribble +
            # pass (median meeting lag 2.6 s on match 1874553), so the
            # IDSSE 1 s rule would keep fast balls only (9% yield).
            # Choice analysis needs the decision moment; meeting lag is
            # banked per row instead (meet_lag_frames, None if unmet).
            f0 = p.start_frame
            frame = frames.get(f0)
            b0 = ball.get(f0)
            if not frame or b0 is None:
                continue
            side = teams.get(p.target_id)
            mates = {pid: pos for pid, pos in frame.items() if teams.get(pid) == side}
            opps = {pid: pos for pid, pos in frame.items() if teams.get(pid) != side}
            if not mates or not opps or p.target_id not in mates:
                continue
            cands = rev.get(p.passer, [])
            passer_pid = None
            is_fallback = False
            if len(cands) == 1 and cands[0] in mates and cands[0] != p.target_id:
                mates.pop(cands[0])
                passer_pid = cands[0]
            else:
                is_fallback = True
                fallback += 1
                others = [pid for pid in mates if pid != p.target_id]
                if not others:
                    degenerate += 1
                    continue
                nearest = min(
                    others,
                    key=lambda pid: (mates[pid][0] - b0[0]) ** 2
                    + (mates[pid][1] - b0[1]) ** 2,
                )
                mates.pop(nearest, None)
            if p.target_id not in mates or not mates:
                continue
            passer_pos = PitchPoint(*b0)
            opp_actors = [
                PressingActor(
                    track_id=tid, team_id="opp", pos_m=PitchPoint(*pos), provider_id=pid
                )
                for tid, (pid, pos) in enumerate(sorted(opps.items()))
            ]
            outlet_pids = sorted(mates)
            margins = []
            for tid, pid in enumerate(outlet_pids):
                pos = mates[pid]
                res = arrival_margin(
                    PressingActor(
                        track_id=tid,
                        team_id=side or "unknown",
                        pos_m=PitchPoint(*pos),
                        provider_id=pid,
                    ),
                    opp_actors,
                    passer_pos,
                )
                margins.append(res.margin_s)
            ranks = rank_outlets(margins)
            meet = None
            for f in range(p.start_frame + 1, p.start_frame + 41):
                b = ball.get(f)
                r = frames.get(f, {}).get(p.target_id)
                if b is None or r is None:
                    continue
                if math.dist(b, r) <= 2.0:
                    meet = f - p.start_frame
                    break
            rows.append(
                {
                    "match": mid,
                    "pass_idx": p.start_frame,
                    "target_id": p.target_id,
                    "complete": p.complete,
                    "n_outlets": len(outlet_pids),
                    "chosen_rank": ranks[outlet_pids.index(p.target_id)].rank,
                    "chosen_margin": margins[outlet_pids.index(p.target_id)],
                    "margins": margins,
                    "outlet_pids": outlet_pids,
                    "passer_fallback": is_fallback,
                    "meet_lag_frames": meet,
                    "passer": p.passer,
                    "passer_team": p.passer_team,
                    "passer_id": passer_pid,
                }
            )
            kept += 1
        print(f"{mid}: {kept} sets ({fallback} fallbacks, {degenerate} degenerate)")
    with open(POOL_PATH, "wb") as f:
        pickle.dump(rows, f)
    print(f"banked {len(rows)} sets -> {POOL_PATH}")


if __name__ == "__main__":
    main()
