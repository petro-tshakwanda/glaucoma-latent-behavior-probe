#!/usr/bin/env python
"""Step 7 - figures, LaTeX tables, a Markdown summary, comparison with the
reference run reported in the manuscript, and a SHA-256 manifest of every
artifact.

  python scripts/07_report.py --run-dir runs/main
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from glaucoma_probe.cli import base_parser, setup  # noqa: E402
from glaucoma_probe.utils import build_run_manifest, load_json, save_json  # noqa: E402

REF = Path(__file__).resolve().parents[1] / "reference_results" / "june2026_colab_gpu.json"

a = base_parser(__doc__).parse_args()
cfg, d = setup(a)
scores = pd.read_csv(d.tables / "stress_trajectory_scores.csv")
if "category" in scores:
    scores = scores[scores.category != "progression"].reset_index(drop=True)
bench = pd.read_csv(d.tables / "probe_benchmark_metrics.csv")
abl = pd.read_csv(d.tables / "probe_ablation.csv")
thr = pd.read_csv(d.tables / "threshold_sensitivity.csv")
clin = load_json(d.metrics / "clinical_test_metrics.json")
pc = load_json(d.probe / "probe_calibration.json")
ev = scores[scores.visit > 0]

# ---- figures
fig, ax = plt.subplots(figsize=(4.5, 4))
for label, col in (("BIS risk", "risk_score"), ("State risk", "state_risk"), ("Delta risk", "delta_risk"), ("Predictive entropy", "uncertainty_entropy")):
    ok = ev[col].notna()
    f, t, _ = roc_curve(ev.loc[ok, "is_anomaly"], ev.loc[ok, col])
    ax.plot(f, t, label=label)
ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=0.8)
ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(d.figures / "probe_roc_comparison.png", dpi=300); plt.close(fig)

summary = ev[ev.corruption != "nominal"].groupby(["corruption", "severity"]).bis.agg(["mean", "sem"]).reset_index()
fig, ax = plt.subplots(figsize=(5.5, 4))
for c, g in summary.groupby("corruption"):
    ax.errorbar(g.severity, g["mean"], yerr=g["sem"], marker="o", capsize=2, label=c)
ax.axhline(pc["warning_threshold"], ls="--", c="grey", lw=0.8)
ax.set_xlabel("Perturbation severity"); ax.set_ylabel("Mean BIS"); ax.legend(frameon=False, fontsize=7, ncol=2)
fig.tight_layout(); fig.savefig(d.figures / "bis_severity_response.png", dpi=300); plt.close(fig)

# ---- LaTeX tables
for df, name in ((bench, "probe_results"), (abl, "probe_ablation"), (thr, "threshold_sensitivity")):
    (d.tables / f"{name}.tex").write_text(df.to_latex(index=False, float_format=lambda x: f"{x:.3f}", escape=True), encoding="utf-8")

# ---- comparison with the reference run
ref = load_json(REF)
rows = []
def cmp(group, key, value, refval, tol):
    rows.append({"group": group, "metric": key, "this_run": value, "reference": refval, "abs_diff": abs(value - refval), "within_tolerance": abs(value - refval) <= tol})
for k in ("roc_auc", "pr_auc", "balanced_accuracy", "sensitivity_recall", "specificity"):
    cmp("clinical", k, clin[k], ref["clinical_test_metrics"][k], ref["tolerance_abs"]["clinical"])
for method, vals in ref["probe_benchmark"].items():
    row = bench[bench.method == method]
    if row.empty:
        continue
    for k in ("roc_auc", "sensitivity_at_5pct_fpr"):
        cmp(f"probe:{method}", k, float(row[k].iloc[0]), vals[k], ref["tolerance_abs"]["probe"] if k == "roc_auc" else 0.08)
comparison = pd.DataFrame(rows)
comparison.to_csv(d.reports / "comparison_with_reference.csv", index=False)

prop = bench[bench.method == "Proposed BIS risk"].iloc[0]
text = f"""# Run summary

Config fast_dev_run = {cfg.fast_dev_run} (if True, do NOT report these numbers).

## Clinical reference model (test set)
ROC AUC {clin['roc_auc']:.3f} [{clin['roc_auc_ci95_low']:.3f}, {clin['roc_auc_ci95_high']:.3f}];
balanced accuracy {clin['balanced_accuracy']:.3f}; sensitivity {clin['sensitivity_recall']:.3f}; specificity {clin['specificity']:.3f};
Brier {clin['brier']:.3f}; ECE {clin['ece_10_bins']:.3f}; temperature {clin['temperature']:.3f}.

## Behavioural probe (controlled stress trajectories)
AUROC {prop.roc_auc:.3f}; AUPRC {prop.pr_auc:.3f} (chance = prevalence {prop.pr_auc_chance:.3f});
sensitivity at 5% FPR {prop.sensitivity_at_5pct_fpr:.3f}; detection rate {prop.detection_rate:.3f}.
Watch threshold {pc['warning_threshold']:.2f}; critical threshold {pc['critical_threshold']:.2f}; PCA variance {pc['pca_explained_variance']:.3f}.

## Reproduction check vs. manuscript reference run
{int(comparison.within_tolerance.sum())} of {len(comparison)} compared metrics within tolerance (see comparison_with_reference.csv).

Interpretation guardrail: these are stress tests of model behaviour under acquisition-type perturbations, not evidence about glaucoma progression.
"""
(d.reports / "run_summary.md").write_text(text, encoding="utf-8")
save_json(build_run_manifest(d.root, {"config": cfg.to_dict()}), d.root / "run_manifest.json")
print(text)
print(comparison.to_string())
