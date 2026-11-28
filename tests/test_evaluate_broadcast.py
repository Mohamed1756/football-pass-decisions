"""Broadcast monitor: banked self-check passes, shifted pools trip it."""

import pickle
import subprocess
import sys

SCRIPT = "scripts/evaluate_broadcast.py"


def _run(*args):
    return subprocess.run(
        [sys.executable, SCRIPT, *args], capture_output=True, text=True
    )


def _choice_rows(rank0_share: float, n: int = 1000):
    n0 = int(n * rank0_share)
    return [{"chosen_rank": 0 if i < n0 else 3, "complete": True} for i in range(n)]


def test_monitor_passes_on_banked():
    r = _run()
    assert r.returncode == 0, r.stdout + r.stderr
    assert r.stdout.count("PASS") >= 2


def test_monitor_trips_on_rank0_shift(tmp_path):
    shifted = tmp_path / "choice.pkl"
    shifted.write_bytes(pickle.dumps(_choice_rows(0.40)))
    r = _run("--choice", str(shifted))
    assert r.returncode == 1, r.stdout
    assert "FAIL rank-0 share" in r.stdout


def test_monitor_trips_on_d1_shift(tmp_path):
    shifted = tmp_path / "targeted.pkl"
    rows = [(0.5, 1)] * 500 + [(2.0, 0)] * 500
    shifted.write_bytes(pickle.dumps((rows, rows)))
    r = _run("--targeted", str(shifted))
    assert r.returncode == 1, r.stdout
    assert "FAIL frozen-edge d1" in r.stdout
