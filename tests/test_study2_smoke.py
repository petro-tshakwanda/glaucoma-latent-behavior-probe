"""End-to-end Study 2 runner on synthetic maps (CPU, offline, ~7 min). Numbers are meaningless."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.slow
def test_study2_runner_smoke(tmp_path):
    env = {**os.environ}
    subprocess.run([sys.executable, "scripts/run_study.py", "--study", "2", "--profile", "smoke",
                    "--data-dir", str(tmp_path / "data"), "--out", str(tmp_path / "runs")], cwd=ROOT, env=env, check=True)
    agg = tmp_path / "runs" / "study2_smoke" / "aggregate" / "macro_values.json"
    values = json.loads(agg.read_text())
    assert values["SiiNSeedsRes"] == "2" and "SiiTechVsProg" in values and "SiiShiftAuroc" in values
    # restore 'pending' placeholders so the smoke numbers never reach the manuscript
    subprocess.run([sys.executable, "scripts/12_aggregate_study2.py", "--placeholders"], cwd=ROOT, check=True)
