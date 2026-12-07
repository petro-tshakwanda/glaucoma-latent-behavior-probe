#!/usr/bin/env python
"""Step 13 (optional, CPU only, no retraining) - re-read demographic fields (sex,
race, ethnicity, age) from the data files and redo the subgroup audit of every run,
then re-aggregate. Needed for runs made before the sex field was read correctly.

  python scripts/13_refresh_demographics.py --study-root runs/study2 --data-dir data/harvard_gdp --show-sex-values
  python scripts/13_refresh_demographics.py --study-root runs/study2 --data-dir data/harvard_gdp --sex-coding 0=female,1=male

Sex is read from the files ('male': 0 = female, 1 = male, per the dataset card) or, when the files
lack it, from the official metadata table ('gender': female/male). --sex-coding is only needed for
another numeric coding. --show-sex-values prints the raw values found in the files and exits.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import pandas as pd  # noqa: E402

from glaucoma_probe import data as D  # noqa: E402
from glaucoma_probe import evaluate as E  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--study-root", required=True)
p.add_argument("--data-dir", required=True)
p.add_argument("--sex-coding", default=None, help="e.g. 0=female,1=male")
p.add_argument("--show-sex-values", action="store_true")
p.add_argument("--no-aggregate", action="store_true", help="for a Study 1 run directory: update tables only")
a = p.parse_args()

if a.show_sex_values:
    for (key, value), n in sorted(D.raw_sex_values(Path(a.data_dir)).items()):
        print(f"field '{key}': value {value!r} in {n} of the first files")
    sys.exit(0)
if a.sex_coding:
    for item in a.sex_coding.split(","):
        code, label = item.split("=")
        D.SEX_CODING[code.strip()] = 1 if label.strip().lower().startswith("m") else 0

demo = D.index_harvard_gdp(Path(a.data_dir), with_hash=False)[["sample_id", "age", "male", "race", "hispanic"]]
if demo["male"].isna().all():
    print("Sex not found in the data files; reading it from the official Harvard-GDP metadata table (network needed).")
    demo = D.fill_sex_from_metadata(demo, D.load_hf_metadata())
print("sex counts:", demo["male"].map({1.0: "male", 0.0: "female"}).fillna("unknown").value_counts().to_dict())
for rd in sorted(Path(a.study_root).glob("*/config.json")):
    rd = rd.parent
    nom_f, pred_f = rd / "tables" / "nominal_test_acquisitions_bis.csv", rd / "metrics" / "clinical_test_predictions.csv"
    if not nom_f.exists() or not pred_f.exists():
        continue
    thr = json.loads((rd / "probe" / "probe_calibration.json").read_text())["warning_threshold"]
    nom = pd.read_csv(nom_f).drop(columns=["age", "male", "race", "hispanic"], errors="ignore").merge(demo, on="sample_id", how="left")
    nom.to_csv(nom_f, index=False)
    E.subgroup_false_alert_audit(nom, thr).to_csv(rd / "tables" / "subgroup_false_alert_audit.csv", index=False)
    E.false_alert_disparity_test(nom, thr).to_csv(rd / "tables" / "subgroup_false_alert_tests.csv", index=False)
    pred = pd.read_csv(pred_f).drop(columns=["age", "male", "race", "hispanic"], errors="ignore").merge(demo, on="sample_id", how="left")
    cal = json.loads((rd / "calibration.json").read_text())
    E.subgroup_clinical_performance(pred, cal["decision_threshold"]).to_csv(rd / "tables" / "subgroup_clinical_performance.csv", index=False)
    print("updated", rd.name)
if not a.no_aggregate:
    subprocess.run([sys.executable, str(ROOT / "scripts" / "12_aggregate_study2.py"), "--study-root", a.study_root], check=True)
