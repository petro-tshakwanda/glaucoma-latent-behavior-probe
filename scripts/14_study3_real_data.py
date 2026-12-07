#!/usr/bin/env python
"""Study 3 - real-data validation of a frozen model + probe (manuscript Section 4.5).

Sub-commands (all use a finished Study 1 or Study 2 run directory, --run-dir):

  recalibrate      site thresholds and change-risk reference from REAL repeat scans
  evaluate         true longitudinal / external data: clinical validity, BIS shift, device changes,
                   poor-quality scans, confirmed progression
  review-queue     blinded clinician review queue for prospective shadow deployment
  analyze-reviews  PPV / NPV / weighted sensitivity / kappa from completed reviews

Examples
  python scripts/14_study3_real_data.py recalibrate --run-dir runs/study2/resnet50_seed2026 \
         --manifest site/repeats.csv --out runs/study3/siteA
  python scripts/14_study3_real_data.py evaluate --run-dir runs/study2/resnet50_seed2026 \
         --manifest site/longitudinal.csv --out runs/study3/siteA --use-site-calibration
  python scripts/14_study3_real_data.py review-queue --out runs/study3/siteA
  python scripts/14_study3_real_data.py analyze-reviews --out runs/study3/siteA --reviews completed_reviews.csv
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from glaucoma_probe import realdata as RD  # noqa: E402
from glaucoma_probe.config import ExperimentConfig  # noqa: E402
from glaucoma_probe.utils import json_default  # noqa: E402


def load_run(run_dir: Path):
    from tensorflow import keras
    cfg = ExperimentConfig(**json.loads((run_dir / "config.json").read_text()))
    return (cfg, keras.models.load_model(run_dir / "checkpoints" / "clinical_final.keras"),
            joblib.load(run_dir / "probe" / "behavioral_integrity_probe.joblib"),
            json.loads((run_dir / "intensity_stats.json").read_text()), json.loads((run_dir / "calibration.json").read_text()))


def dump(obj, path: Path):
    path.write_text(json.dumps(obj, indent=2, default=json_default)); print(json.dumps({k: v for k, v in obj.items() if not k.endswith("_reference")}, indent=2, default=json_default))


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = p.add_subparsers(dest="cmd", required=True)
for name in ("recalibrate", "evaluate"):
    s = sub.add_parser(name)
    s.add_argument("--run-dir", required=True); s.add_argument("--manifest", required=True); s.add_argument("--out", required=True)
    s.add_argument("--image-base", default=None, help="folder that relative image paths are relative to (default: the manifest's folder)")
    s.add_argument("--um-scale", type=float, default=1.0); s.add_argument("--um-offset", type=float, default=0.0)
    s.add_argument("--flip-left-eyes", action="store_true", help="mirror maps whose eye_id ends with OS/L (if the site stores left eyes unmirrored)")
    if name == "evaluate":
        s.add_argument("--use-site-calibration", action="store_true", help="use thresholds and change reference from 'recalibrate'")
s = sub.add_parser("review-queue"); s.add_argument("--out", required=True); s.add_argument("--normal-per-alert", type=float, default=1.0)
s = sub.add_parser("analyze-reviews"); s.add_argument("--out", required=True); s.add_argument("--reviews", required=True)
a = p.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)


def flip_mask(df):
    return df.eye_id.astype(str).str.upper().str.contains(r"(OS|_L|-L)$") if a.flip_left_eyes else pd.Series(False, index=df.index)


def score(df, model, probe, stats, cal, cfg, prev, **thr):
    """Score all rows in one pass (keeps previous-visit links); left eyes are mirrored if requested."""
    flip = flip_mask(df).to_numpy()
    sc, lat = RD.score_rows(df, model, probe, stats, cal, cfg, prev, a.um_scale, a.um_offset, False, **thr)
    if flip.any():
        sc_f, lat_f = RD.score_rows(df, model, probe, stats, cal, cfg, prev, a.um_scale, a.um_offset, True, **thr)
        sc.loc[flip] = sc_f.loc[flip]; lat[flip] = lat_f[flip]
    return sc, lat


if a.cmd == "recalibrate":
    cfg, model, probe, stats, cal = load_run(Path(a.run_dir))
    df = RD.read_manifest(a.manifest, a.image_base)
    prev = RD.first_in_session(df)
    sc, lat = score(df, model, probe, stats, cal, cfg, prev)
    site, cv = RD.recalibrate(sc, probe, lat, prev, cfg.warning_nominal_fpr, cfg.critical_nominal_fpr, cfg.seed)
    sc.to_csv(out / "repeat_scans_scored.csv", index=False); cv.to_csv(out / "recalibration_crossfit.csv", index=False)
    dump(site, out / "site_calibration.json"); print(cv.round(3).to_string())

elif a.cmd == "evaluate":
    cfg, model, probe, stats, cal = load_run(Path(a.run_dir))
    thr = {}
    if a.use_site_calibration:
        site = json.loads((out / "site_calibration.json").read_text())
        probe = RD.site_adapted_probe(probe, site)
        thr = {"warning": site["warning_threshold"], "critical": site["critical_threshold"]}
    df = RD.read_manifest(a.manifest, a.image_base)
    sc, _ = score(df, model, probe, stats, cal, cfg, RD.previous_in_eye(df), **thr)
    sc.to_csv(out / "longitudinal_scans_scored.csv", index=False)
    ref = np.load(Path(a.run_dir) / "probe" / "validation_nominal_bis.npy")
    res = RD.evaluate_longitudinal(sc, ref, cal["decision_threshold"], cfg.bootstrap_iterations, cfg.seed)
    res["thresholds"] = thr or {"warning": probe.warning_threshold, "critical": probe.critical_threshold, "source": "development (Harvard-GDP validation)"}
    dump(res, out / "study3_results.json")

elif a.cmd == "review-queue":
    sc = pd.read_csv(out / "longitudinal_scans_scored.csv")
    queue, key = RD.make_review_queue(sc, a.normal_per_alert)
    queue.to_csv(out / "review_queue_for_clinicians.csv", index=False); key.to_csv(out / "review_key_DO_NOT_SHARE.csv", index=False)
    print(f"{len(queue)} scans to review ({(key.alert_level != 'normal').sum()} flagged + {(key.alert_level == 'normal').sum()} sampled normal).")
    print("Send review_queue_for_clinicians.csv to reviewers; keep review_key_DO_NOT_SHARE.csv with the study team.")

else:
    key = pd.read_csv(out / "review_key_DO_NOT_SHARE.csv")
    res = RD.analyse_reviews(pd.read_csv(a.reviews), key)
    dump(res, out / "review_analysis.json")
