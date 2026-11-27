"""Fetch one SkillCorner open-data match (tracking LFS + small files).

Reproducible pull for the broadcast re-bank: given a match id from
data/matches, resolves the LFS pointer, batch-downloads the tracking
blob, and pulls match.json + event CSVs alongside. Default out dir
/tmp/sk_raw/<id> (ephemeral; banked pools are the artifact, never raw).

  python3 scripts/fetch_skillcorner.py 1874553 [--out /tmp/sk_raw]
"""

import json
import os
import subprocess
import sys

REPO = "https://raw.githubusercontent.com/SkillCorner/opendata/master"
LFS_BATCH = "https://github.com/SkillCorner/opendata.git/info/lfs/objects/batch"


def _raw(url: str) -> bytes:
    return subprocess.run(["curl", "-s", url], capture_output=True, check=True).stdout


def _pointer(match: str) -> tuple:
    txt = _raw(
        f"{REPO}/data/matches/{match}/{match}_tracking_extrapolated.jsonl"
    ).decode()
    oid = size = None
    for line in txt.splitlines():
        if line.startswith("oid sha256:"):
            oid = line.split(":")[1]
        if line.startswith("size "):
            size = int(line.split()[1])
    if oid is None or size is None:
        raise ValueError(f"no LFS pointer for match {match}")
    return oid, size


def main() -> None:
    match = sys.argv[1] if len(sys.argv) > 1 else "1874553"
    base = sys.argv[2] if len(sys.argv) > 2 else "/tmp/sk_raw"
    outdir = os.path.join(base, match)
    os.makedirs(outdir, exist_ok=True)
    oid, size = _pointer(match)
    req = {
        "operation": "download",
        "transfers": ["basic"],
        "objects": [{"oid": oid, "size": size}],
    }
    r = subprocess.run(
        [
            "curl",
            "-s",
            "-X",
            "POST",
            LFS_BATCH,
            "-H",
            "Content-Type: application/json",
            "-H",
            "Accept: application/vnd.git-lfs+json",
            "-d",
            json.dumps(req),
        ],
        capture_output=True,
        check=True,
        text=True,
    ).stdout
    url = json.loads(r)["objects"][0]["actions"]["download"]["href"]
    dest = os.path.join(outdir, "tracking.jsonl")
    if not (os.path.exists(dest) and os.path.getsize(dest) == size):
        subprocess.run(
            ["curl", "-s", "-o", dest, "-C", "-", "--retry", "3", url], check=True
        )
    for name in (
        f"{match}_match.json",
        f"{match}_dynamic_events.csv",
        f"{match}_phases_of_play.csv",
    ):
        dest = os.path.join(outdir, name)
        if not os.path.exists(dest):
            with open(dest, "wb") as f:
                f.write(_raw(f"{REPO}/data/matches/{match}/{name}"))
    print(f"match {match}: tracking + events ready in {outdir}")


if __name__ == "__main__":
    main()
