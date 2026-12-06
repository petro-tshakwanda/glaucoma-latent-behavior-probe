#!/usr/bin/env python
"""Step 10 (Study 2) - how much do false-alert rates depend on the assumed size of
benign repeat-scan variability? The probe (calibrated at repeat_scale=1) scores
clean->repeat pairs of every test map generated at scales 0.5, 1, 2 and 3.

  python scripts/10_repeat_sensitivity.py --run-dir runs/study2/resnet50_seed2026
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import dataclasses  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tensorflow import keras  # noqa: E402

from glaucoma_probe.cli import base_parser, setup  # noqa: E402
from glaucoma_probe.probe import create_nominal_pairs  # noqa: E402
from glaucoma_probe.utils import load_json, save_table  # noqa: E402

a = base_parser(__doc__).parse_args()
cfg, d = setup(a)
idx = pd.read_csv(d.root / "index.csv")
stats = load_json(d.root / "intensity_stats.json")
model = keras.models.load_model(d.checkpoints / "clinical_final.keras")
probe = joblib.load(d.probe / "behavioral_integrity_probe.joblib")
te = idx[idx.split == "test"].reset_index(drop=True)
rows = []
for k in (0.5, 1.0, 2.0, 3.0):
    pairs = create_nominal_pairs(te, stats, model, dataclasses.replace(cfg, repeat_scale=k))
    comp = probe.component_risks(pairs["repeat_latents"], pairs["repeat_quality"], previous_latents=pairs["clean_latents"])
    bis = probe.bis_from_components(comp)
    rows.append({"repeat_scale": k, "n": len(bis), "median_bis": float(np.median(bis)),
                 "false_alert_rate_watch": float((bis < probe.warning_threshold).mean()),
                 "false_alert_rate_critical": float((bis < probe.critical_threshold).mean()),
                 "mean_change_risk": float(comp.delta_risk.mean())})
out = pd.DataFrame(rows)
save_table(out, d.tables / "repeat_sensitivity.csv")
print(out.round(3).to_string())
