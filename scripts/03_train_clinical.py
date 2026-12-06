#!/usr/bin/env python
"""Step 3 - two-stage training of the ResNet-50 clinical reference model,
validation-only temperature scaling and threshold selection, test evaluation
with patient-clustered bootstrap CIs.

  python scripts/03_train_clinical.py --run-dir runs/main
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from glaucoma_probe.cli import base_parser, require, setup  # noqa: E402
from glaucoma_probe.data import target_column  # noqa: E402
from glaucoma_probe.model import (binary_classification_metrics, build_resnet50_clinical_model, choose_threshold, class_weights,  # noqa: E402
                                  clustered_bootstrap_ci, compile_clinical_model, configure_fine_tuning, fit_isotonic, fit_temperature,
                                  make_callbacks, sigmoid, threshold_for_sensitivity)
from glaucoma_probe.preprocess import make_tf_dataset  # noqa: E402
from glaucoma_probe.utils import load_json, save_json, save_table  # noqa: E402

a = base_parser(__doc__).parse_args()
cfg, d = setup(a)
target = target_column(cfg.clinical_task)
idx = pd.read_csv(require(d.root / "index.csv", "02_prepare_index.py"))
stats = load_json(d.root / "intensity_stats.json")
tr, va, te = (idx[idx.split == s].copy() for s in ("train", "val", "test"))
train_ds, _ = make_tf_dataset(tr, stats, target, cfg, training=True)
val_ds, va_used = make_tf_dataset(va, stats, target, cfg, training=False)
test_ds, te_used = make_tf_dataset(te, stats, target, cfg, training=False)

model, backbone = build_resnet50_clinical_model(cfg)
compile_clinical_model(model, cfg.head_learning_rate, cfg)
cw = class_weights(tr, target)
print("class weights", cw)
h1 = model.fit(train_ds, validation_data=val_ds, epochs=3 if cfg.fast_dev_run else cfg.head_epochs, class_weight=cw,
               callbacks=make_callbacks("head", d.checkpoints, d.logs, cfg), verbose=2)
configure_fine_tuning(backbone, cfg.unfreeze_last_n)
compile_clinical_model(model, cfg.finetune_learning_rate, cfg)
h2 = model.fit(train_ds, validation_data=val_ds, epochs=2 if cfg.fast_dev_run else cfg.finetune_epochs, class_weight=cw,
               callbacks=make_callbacks("finetune", d.checkpoints, d.logs, cfg), verbose=2)
hist = pd.concat([pd.DataFrame(h.history).assign(stage=i + 1) for i, h in enumerate((h1, h2))], ignore_index=True)
hist.insert(0, "epoch", np.arange(len(hist)))
save_table(hist, d.root / "training_history.csv")
model.save(d.checkpoints / "clinical_final.keras")

val_logits = model.predict(val_ds, verbose=0).reshape(-1)
test_logits = model.predict(test_ds, verbose=0).reshape(-1)
yv = va_used[target].to_numpy(int); yt = te_used[target].to_numpy(int)
T = fit_temperature(val_logits, yv)
pv, pt = sigmoid(val_logits / T), sigmoid(test_logits / T)
thr = choose_threshold(yv, pv)
m = binary_classification_metrics(yt, pt, thr)
m["temperature"] = T
ev = te_used[["sample_id", "patient_id"]].copy(); ev["label"] = yt; ev["probability"] = pt
for name in ("roc_auc", "pr_auc", "balanced_accuracy", "sensitivity_recall", "specificity", "f1"):
    lo, hi = clustered_bootstrap_ci(ev, lambda f, n=name: binary_classification_metrics(f.label, f.probability, thr)[n],
                                    "patient_id", cfg.bootstrap_iterations, cfg.seed)
    m[f"{name}_ci95_low"], m[f"{name}_ci95_high"] = lo, hi
# Study 2 additions: high-sensitivity screening operating point and isotonic calibration (both chosen on validation only)
thr_hs = threshold_for_sensitivity(yv, pv, cfg.target_sensitivity)
m_hs = binary_classification_metrics(yt, pt, thr_hs)
iso = fit_isotonic(pv, yv)
pt_iso = np.clip(iso.predict(pt), 1e-6, 1 - 1e-6)
m_iso = binary_classification_metrics(yt, pt_iso, choose_threshold(yv, iso.predict(pv)))
m_raw = binary_classification_metrics(yt, sigmoid(test_logits), 0.5)
save_json({"youden": m, "high_sensitivity": m_hs, "isotonic": m_iso, "uncalibrated_sigmoid": m_raw,
           "target_sensitivity": cfg.target_sensitivity}, d.metrics / "clinical_operating_points.json")
save_json(m, d.metrics / "clinical_test_metrics.json")
save_json({"temperature": T, "decision_threshold": thr, "high_sensitivity_threshold": thr_hs}, d.root / "calibration.json")
ev["logit"] = test_logits
save_table(ev, d.metrics / "clinical_test_predictions.csv")
vv = va_used[["sample_id", "patient_id"]].copy(); vv["label"] = yv; vv["logit"] = val_logits; vv["probability"] = pv
save_table(vv, d.metrics / "clinical_val_predictions.csv")
print(pd.Series(m).round(4).to_string())
