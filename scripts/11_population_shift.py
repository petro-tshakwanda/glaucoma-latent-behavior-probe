#!/usr/bin/env python
"""Step 11 (Study 2) - natural population shift. In a run trained with
train_stratum=age_le_median, compares BIS and classifier performance on
in-stratum (younger) versus out-of-stratum (older) TEST patients, using clean
acquisitions and benign repeats. In ordinary runs it reports the same contrast
by training-age median as a control.

  python scripts/11_population_shift.py --run-dir runs/study2/resnet50_age_shift
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from glaucoma_probe.cli import base_parser, require, setup  # noqa: E402
from glaucoma_probe import evaluate as E  # noqa: E402
from glaucoma_probe.utils import load_json, save_json, save_table  # noqa: E402

a = base_parser(__doc__).parse_args()
cfg, d = setup(a)
idx = pd.read_csv(d.root / "index.csv")
nom = pd.read_csv(require(d.tables / "nominal_test_acquisitions_bis.csv", "06_extended_analyses.py"))
pred = pd.read_csv(d.metrics / "clinical_test_predictions.csv")
probe = joblib.load(d.probe / "behavioral_integrity_probe.joblib")
cal = load_json(d.root / "calibration.json")
summary = load_json(d.root / "split_summary.json")
cut = summary.get("age_cut_years", float(idx.loc[idx.split == "train", "age"].median()))
nom["out_of_stratum"] = (nom.age > cut).astype(int)
pred = pred.merge(idx[["sample_id", "age"]], on="sample_id")
pred["out_of_stratum"] = (pred.age > cut).astype(int)
rows = []
for flag, g in nom.groupby("out_of_stratum"):
    p = pred[pred.out_of_stratum == flag]
    yhat = (p.probability >= cal["decision_threshold"]).astype(int)
    rows.append({"stratum": "older (out of training stratum)" if flag else "younger (in training stratum)",
                 "n_maps": int(len(p)), "median_bis": float(nom.loc[nom.out_of_stratum == flag, "bis"].median()),
                 "alert_rate_watch": float((g.bis < probe.warning_threshold).mean()),
                 "clinical_auroc": E.safe_auc(p.label, p.probability), "clinical_accuracy": float((yhat == p.label).mean())})
out = pd.DataFrame(rows)
save_table(out, d.tables / "population_shift.csv")
save_json({"train_stratum": cfg.train_stratum, "age_cut_years": cut,
           "auroc_bis_risk_older_vs_younger": E.safe_auc(nom.out_of_stratum, 1 - nom.bis / 100.0)}, d.metrics / "population_shift.json")
print(out.round(3).to_string())
