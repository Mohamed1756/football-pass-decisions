"""Passer-trait verdict stays pinned: null holds on broadcast."""

import subprocess
import sys


def test_traits_verdict_pinned():
    r = subprocess.run(
        [sys.executable, "scripts/choice_traits.py"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    assert "above-uniform: 24/192" in r.stdout
    assert "r=0.101 [-0.042,0.239] n=192" in r.stdout
    assert "verdict: null stands" in r.stdout
