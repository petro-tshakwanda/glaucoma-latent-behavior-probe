"""End-to-end Study 1 pipeline on synthetic maps (CPU, offline, ~2 min). Numbers are meaningless."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.slow
def test_study1_pipeline_on_synthetic_data(tmp_path):
    subprocess.run([sys.executable, "scripts/run_study.py", "--study", "1", "--profile", "smoke",
                    "--data-dir", str(tmp_path / "data"), "--out", str(tmp_path / "runs")], cwd=ROOT, check=True)
    run = tmp_path / "runs" / "study1_reference"
    for rel in ("index.csv", "calibration.json", "checkpoints/clinical_final.keras", "probe/behavioral_integrity_probe.joblib",
                "tables/stress_trajectory_scores.csv", "tables/probe_benchmark_metrics.csv", "tables/per_family_metrics.csv",
                "tables/subgroup_false_alert_audit.csv", "reports/run_summary.md", "reports/comparison_with_reference.csv", "run_manifest.json"):
        assert (run / rel).exists(), rel
    scores = pd.read_csv(run / "tables" / "stress_trajectory_scores.csv")
    assert scores.bis.between(0, 100).all()
    assert set(scores.corruption) == {"nominal", "gaussian_noise", "blur", "intensity_drift", "rotation", "occlusion", "sector_dropout"}
