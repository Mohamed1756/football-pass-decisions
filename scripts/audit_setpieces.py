"""Set-piece contamination audit: are banked pools mixing distributions?

Three cuts, no pool writes:
A. StatsBomb events level (data/*/events, on disk): ground passes by
   pass.type -> n + incompletion. Execution-level flag, no join needed.
B. DFL events level (/tmp/idsse_raw, re-downloadable): Height=flat plays
   by FromOpenPlay -> n + incompletion.
C. LaLiga join (banked sb360_laliga_choice_sets.pkl x /tmp/sb360_1190
   events by event_uuid): set-piece share of the 26,906 choice sets +
   chosen-margin distribution with/without them. (Chosen-outcome curves
   are impossible: the banked pool is success-only, see report.)
and the flag rule (tag at re-cut, never silently pool) is recorded.
Else -> bank separately.

SkillCorner raw is not on disk (no possession CSVs found), so the
14,822 broadcast rows are unauditable here: disclosed, not fixed.
"""

import collections
import glob
import json
import os
import pickle
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, ".")

LEAGUES = ["wc2022", "euro2020", "euro2024", "laliga", "wwc2023"]
SB360_RAW = "/tmp/sb360_1190"
IDSSE_RAW = "/tmp/idsse_raw"
LALIGA_POOL = "data/pooled/sb360_laliga_choice_sets.pkl"


def part_a_statsbomb() -> None:
    print("A. StatsBomb ground passes by pass.type (execution flag):")
    for lg in LEAGUES:
        files = glob.glob(f"data/{lg}/events/*.json")
        if not files:
            print(f"  {lg}: no events on disk, skipped")
            continue
        counts: dict = collections.Counter()
        fails: dict = collections.Counter()
        for f in files:
            for x in json.load(open(f)):
                if not isinstance(x, dict) or x.get("type", {}).get("name") != "Pass":
                    continue
                p = x.get("pass") or {}
                if (p.get("height") or {}).get("name") != "Ground Pass":
                    continue
                pt = (p.get("type") or {}).get("name", "?")
                counts[pt] += 1
                if (p.get("outcome") or {}).get("name") == "Incomplete":
                    fails[pt] += 1
        n = sum(counts.values())
        sp = sum(
            v
            for k, v in counts.items()
            if k != "?" and k not in ("Recovery", "Interception")
        )
        print(
            f"  {lg}: {len(files)} matches, {n} ground; set-piece exec {sp} ({sp / max(n, 1):.3f})"
        )
        for k, v in counts.most_common():
            print(f"    {k}: {v} fail={fails[k] / max(v, 1):.3f}")


def part_b_dfl() -> None:
    print("B. DFL Height=flat plays by FromOpenPlay:")
    files = glob.glob(os.path.join(IDSSE_RAW, "DFL_03_02_events_raw_*.xml"))
    if not files:
        print("  /tmp/idsse_raw missing, skipped")
        return
    counts: dict = collections.Counter()
    fails: dict = collections.Counter()
    for f in files:
        for event in ET.parse(f).getroot().iter("Event"):
            for play in event:
                if play.tag != "Play" or play.attrib.get("Height") != "flat":
                    continue
                ev = play.attrib.get("Evaluation", "")
                if ev not in ("successfullyCompleted", "unsuccessful"):
                    continue
                key = "open" if play.attrib.get("FromOpenPlay") == "true" else "restart"
                counts[key] += 1
                fails[key] += ev == "unsuccessful"
    n = sum(counts.values())
    for k in ("open", "restart"):
        v = counts[k]
        print(f"  {k}: {v} ({v / max(n, 1):.3f}) fail={fails[k] / max(v, 1):.3f}")


def part_c_laliga_join() -> None:
    print("C. LaLiga banked choice sets x pass.type (event_uuid join):")
    if not os.path.exists(LALIGA_POOL) or not os.path.isdir(SB360_RAW):
        print("  pool or /tmp/sb360_1190 missing, skipped")
        return
    rows = pickle.load(open(LALIGA_POOL, "rb"))
    type_by_id: dict = {}
    for epath in glob.glob(os.path.join(SB360_RAW, "events-*.json")):
        for x in json.load(open(epath)):
            if isinstance(x, dict) and x.get("type", {}).get("name") == "Pass":
                pb = x.get("pass") or {}
                type_by_id[str(x.get("id"))] = (pb.get("type") or {}).get("name", "?")
    import statistics

    counts: dict = collections.Counter()
    missed = 0
    margins_all: list = []
    margins_reg: list = []
    margins_sp: list = []
    for r in rows:
        pt = type_by_id.get(r["event_uuid"])
        if pt is None:
            missed += 1
            continue
        counts[pt] += 1
        margins_all.append(r["chosen_margin"])
        if pt in ("Corner", "Free Kick", "Goal Kick", "Kick Off", "Throw In"):
            margins_sp.append(r["chosen_margin"])
        else:
            margins_reg.append(r["chosen_margin"])
    n = sum(counts.values())
    sp = len(margins_sp)
    print(
        f"  {len(rows)} rows, {missed} unjoined; set-piece exec {sp} ({sp / max(n, 1):.4f})"
    )
    for k, v in counts.most_common():
        print(f"    {k}: {v}")
    print("  chosen_margin median/mean: all vs regular-only vs set-piece-only")
    for name, vals in (("all", margins_all), ("reg", margins_reg), ("sp", margins_sp)):
        if vals:
            print(
                f"    {name}: med={statistics.median(vals):.3f} mean={statistics.fmean(vals):.3f} n={len(vals)}"
            )


def main() -> None:
    part_a_statsbomb()
    part_b_dfl()
    part_c_laliga_join()


if __name__ == "__main__":
    main()
