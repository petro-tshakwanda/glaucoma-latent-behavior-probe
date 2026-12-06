#!/usr/bin/env python
"""Step 8 (Study 2) - simulated structural RNFL thinning versus technical drift.
Needs a run with include_progression=true.

  python scripts/08_progression_vs_drift.py --run-dir runs/study2/resnet50_seed2026
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from glaucoma_probe.cli import base_parser, require, setup  # noqa: E402
from glaucoma_probe import evaluate as E  # noqa: E402
from glaucoma_probe.utils import save_table  # noqa: E402

a = base_parser(__doc__).parse_args()
cfg, d = setup(a)
scores = pd.read_csv(require(d.tables / "stress_trajectory_scores.csv", "05_stress_benchmark.py"))
if "category" not in scores or not (scores.category == "progression").any():
    print("No progression trajectories in this run (include_progression=false); skipping.")
    sys.exit(0)
probe = joblib.load(d.probe / "behavioral_integrity_probe.joblib")
summ, contrasts, by_kind = E.progression_vs_drift(scores, probe.warning_threshold)
save_table(summ, d.tables / "progression_vs_drift_by_severity.csv")
save_table(contrasts, d.tables / "progression_vs_drift_contrasts.csv")
save_table(by_kind, d.tables / "progression_by_kind.csv")
print(contrasts.round(3).to_string()); print(by_kind.round(3).to_string())
