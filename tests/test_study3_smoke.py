"""End-to-end Study 3 workflow on a synthetic Study 1 smoke run (CPU, offline, ~4 min)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


@pytest.mark.slow
def test_study3_workflow(tmp_path):
    run("scripts/run_study.py", "--study", "1", "--profile", "smoke", "--data-dir", str(tmp_path / "data"), "--out", str(tmp_path / "runs"))
    rd, site, out = tmp_path / "runs" / "study1_reference", tmp_path / "site", tmp_path / "s3"
    run("scripts/15_make_example_manifests.py", "--run-dir", str(rd), "--out", str(site))
    run("scripts/14_study3_real_data.py", "recalibrate", "--run-dir", str(rd), "--manifest", str(site / "repeats.csv"), "--out", str(out))
    run("scripts/14_study3_real_data.py", "evaluate", "--run-dir", str(rd), "--manifest", str(site / "longitudinal.csv"), "--out", str(out), "--use-site-calibration")
    res = json.loads((out / "study3_results.json").read_text())
    assert res["eyes_with_3plus_visits"] > 0 and "device_change" in res and "progression" in res
    run("scripts/14_study3_real_data.py", "review-queue", "--out", str(out))
    q = pd.read_csv(out / "review_queue_for_clinicians.csv")
    rng = np.random.default_rng(0)
    pd.DataFrame([{"review_id": r, "technical_problem (yes/no)": rng.choice(["yes", "no"]), "reviewer_id": who}
                  for r in q.review_id for who in ("A", "B")]).to_csv(tmp_path / "reviews.csv", index=False)
    run("scripts/14_study3_real_data.py", "analyze-reviews", "--out", str(out), "--reviews", str(tmp_path / "reviews.csv"))
    assert "ppv_alert_for_technical_problem" in json.loads((out / "review_analysis.json").read_text())
