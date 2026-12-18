"""The single-player DP answers exactly as recorded (tests/eval/run_sp_v01.json)."""
from __future__ import annotations

import json
from pathlib import Path

from yamawake import run_sp
from sp_cases import digest, payloads

FIXTURE = Path(__file__).resolve().parent / "run_sp_v01.json"


def test_run_sp_matches_the_v01_digest():
    assert digest(run_sp) == json.loads(FIXTURE.read_text())
