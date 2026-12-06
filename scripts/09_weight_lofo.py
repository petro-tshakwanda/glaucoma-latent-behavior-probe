#!/usr/bin/env python
"""Step 9 (Study 2) - are a-priori BIS weights adequate? Tune weights on a DEVELOPMENT
set built from VALIDATION maps, leaving out one perturbation family at a time, and
evaluate on the TEST trajectories of the held-out family.

  python scripts/09_weight_lofo.py --run-dir runs/study2/resnet50_seed2026
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import dataclasses  # noqa: E402

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
from tensorflow import keras  # noqa: E402

from glaucoma_probe.cli import base_parser, require, setup  # noqa: E402
from glaucoma_probe.data import target_column  # noqa: E402
from glaucoma_probe import evaluate as E  # noqa: E402
from glaucoma_probe.perturb import generate_and_infer, score_from_arrays  # noqa: E402
from glaucoma_probe.utils import load_json, save_table  # noqa: E402

a = base_parser(__doc__).parse_args()
cfg, d = setup(a)
idx = pd.read_csv(d.root / "index.csv")
stats = load_json(d.root / "intensity_stats.json")
cal = load_json(d.root / "calibration.json")
model = keras.models.load_model(d.checkpoints / "clinical_final.keras")
probe = joblib.load(d.probe / "behavioral_integrity_probe.joblib")
test_scores = pd.read_csv(require(d.tables / "stress_trajectory_scores.csv", "05_stress_benchmark.py"))

dev_cfg = dataclasses.replace(cfg, include_progression=False)
meta, lat, logit, q = generate_and_infer(idx[idx.split == "val"], stats, target_column(cfg.clinical_task), model, dev_cfg, seed_offset=200)
dev = score_from_arrays(meta, lat, logit, q, probe, cal["temperature"], cal["decision_threshold"])
save_table(dev, d.tables / "dev_trajectory_scores.csv")
lofo = E.weight_lofo(dev, test_scores, (cfg.bis_state_weight, cfg.bis_delta_weight, cfg.bis_quality_weight))
save_table(lofo, d.tables / "weight_lofo.csv")
print(lofo.round(3).to_string())
