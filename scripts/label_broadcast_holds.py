"""Bank per-reception hold durations on SkillCorner broadcast tracking.

Raw prerequisite: the 20 A-League matches under /tmp/sk_raw/<id>/
(fetch via scripts/fetch_skillcorner.py) plus the banked choice sets
(data/pooled/skillcorner_choice_sets_labeled.pkl) for pass identity,
meet timing, and outcome.

Clock mirrors gate 1 (attempt.md): t=0 is receipt, here the banked
meet frame (ball within 2 m of the target). Hold ends at the next
possession row start after t=0: same-team row = pass exit, other-team
row = loss exit. No next row: cut (dropped, counted), never censored —
same rule as the IDSSE banking. Engagement rows are context, never
exits. Stoppage is a structural zero (possession rows only).

Provenance over novelty: the row-start-vs-meet probe (30 receipts,
match 1874553) shows receiver rows start 0-3 frames after the meet,
so event-native and tracking-native clocks agree; the script still
times from the meet frame (exact), not the row (quantized).
"""

import bisect
import collections
import csv
import glob
import json
import os
import pickle
import sys

sys.path.insert(0, ".")

from src.io.skillcorner import _read_tracking

RAW_DIR = "/tmp/sk_raw"
CHOICE_PATH = "data/pooled/skillcorner_choice_sets_labeled.pkl"
POOL_PATH = "data/pooled/skillcorner_holds_labeled.pkl"
HZ = 10.0


def zone_of(x_m: float) -> str:
    if x_m < 35.0:
        return "def"
    if x_m < 70.0:
        return "mid"
    return "att"


def main() -> None:
    rows = pickle.load(open(CHOICE_PATH, "rb"))
    by_match: dict = collections.defaultdict(list)
    for r in rows:
        if r["meet_lag_frames"] is None:
            continue
        by_match[r["match"]].append(r)
    out = []
    counts = collections.Counter()
    for mid in sorted(by_match):
        base = os.path.join(RAW_DIR, str(mid))
        mp = os.path.join(base, f"{mid}_match.json")
        ev = glob.glob(os.path.join(base, "*_dynamic_events.csv"))
        tr = os.path.join(base, "tracking.jsonl")
        if not (os.path.exists(mp) and ev and os.path.exists(tr)):
            print(f"{mid}: missing raw, skipped")
            continue
        meta = json.load(open(mp))
        teams = {}
        for p in meta.get("players", []):
            pid = str(p.get("player_id", p.get("id", "")))
            tid = str(p.get("team_id", ""))
            teams[pid] = tid
        home_id = str(meta.get("home_team", {}).get("id", ""))
        poss = []
        with open(ev[0], newline="") as f:
            for e in csv.DictReader(f):
                if e["event_type"] != "player_possession":
                    continue
                try:
                    sf = int(float(e["frame_start"]))
                except (TypeError, ValueError):
                    continue
                poss.append(
                    (sf, e["team_id"], e["player_id"], e.get("pass_outcome", ""))
                )
        poss.sort()
        starts = [sf for sf, _, _, _ in poss]
        length = float(meta.get("pitch_length", 105.0) or 105.0)
        width = float(meta.get("pitch_width", 68.0) or 68.0)
        frames = _read_tracking(tr, length, width)
        kept = dropped = 0
        for r in by_match[mid]:
            t0 = r["pass_idx"] + r["meet_lag_frames"]
            i = bisect.bisect_right(starts, t0)
            j = i
            while j < len(poss) and poss[j][2] == r["target_id"]:
                j += 1
            if j >= len(poss):
                dropped += 1
                continue
            nsf, nteam, _, _ = poss[j]
            own_failed = any(
                oc == "unsuccessful" for k in range(i, j) for _, _, _, oc in [poss[k]]
            )
            side = "home" if teams.get(r["target_id"]) == home_id else "away"
            nside = "home" if nteam == home_id else "away"
            if own_failed:
                exit_kind = "loss"
            else:
                exit_kind = "pass" if nside == side else "loss"
            rx = frames.get(t0, {}).get(r["target_id"], (None, None))[0]
            if rx is None:
                rx = frames.get(t0 - 1, {}).get(r["target_id"], (None, None))[0]
            if rx is None:
                rx = frames.get(t0 + 1, {}).get(r["target_id"], (None, None))[0]
            out.append(
                {
                    "match": mid,
                    "pass_idx": r["pass_idx"],
                    "target_id": r["target_id"],
                    "complete": r["complete"],
                    "t0_frame": t0,
                    "hold_s": round((nsf - t0) / HZ, 2),
                    "hold_exit": exit_kind,
                    "recept_x_m": round(rx, 2) if rx is not None else None,
                    "zone": zone_of(rx) if rx is not None else None,
                }
            )
            kept += 1
        counts[mid] = (kept, dropped)
        print(f"{mid}: {kept} holds ({dropped} cut: no next possession)")
    print(f"banked {len(out)} holds -> {POOL_PATH}")
    with open(POOL_PATH, "wb") as f:
        pickle.dump(out, f)


if __name__ == "__main__":
    main()
