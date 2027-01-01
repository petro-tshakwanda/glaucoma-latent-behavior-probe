#!/usr/bin/env python
"""Step 19 - reviewer-requested experiments that need the frozen model and the maps
(inference only: nothing is retrained). GPU recommended (~5 min per run), CPU works.

  R5 simulated structural progression WITH and WITHOUT repeat-scan acquisition noise, and
     sensitivity to the thinning parameters (diffuse 10/20/30%; wedge 20/40/60 deg wide,
     30/50/70% deep); technical perturbations are regenerated with the same noise so that
     both are compared under the same acquisition conditions. The wedge position is drawn
     once per trajectory (the defect deepens in place).
  R6 site recalibration under larger repeat-scan variability (scales 0.5, 1, 2, 3): fixed
     thresholds; thresholds re-estimated from repeat pairs at that variability; thresholds and
     change-risk reference both re-estimated. False alerts on independent test repeat pairs at
     the same variability, and sensitivity on the saved perturbed follow-ups.

  python scripts/19_revision_inference.py --run-dir runs/study2/resnet50_seed2026
"""
import dataclasses
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from tensorflow import keras  # noqa: E402

from glaucoma_probe import revision as V  # noqa: E402
from glaucoma_probe.cli import base_parser, require, setup  # noqa: E402
from glaucoma_probe.data import target_column  # noqa: E402
from glaucoma_probe.perturb import apply_corruption, families_for, score_from_arrays  # noqa: E402
from glaucoma_probe.preprocess import load_rnflt_map, normalize_map_01, quality_features  # noqa: E402
from glaucoma_probe.probe import apply_nominal_repeat, create_nominal_pairs, infer_images  # noqa: E402
from glaucoma_probe.review import eval_mask  # noqa: E402
from glaucoma_probe.utils import load_json, save_json, save_table  # noqa: E402

p = base_parser(__doc__)
p.add_argument("--max-sources", type=int, default=None, help="limit the number of test maps (default: all)")
p.add_argument("--skip", choices=["progression", "recalibration"], default=None)
a = p.parse_args()
cfg, d = setup(a)
out = d.root / "revision"
out.mkdir(exist_ok=True)
t0 = time.time()
target = target_column(cfg.clinical_task)
idx = pd.read_csv(require(d.root / "index.csv", "02_prepare_index.py"))
stats = load_json(d.root / "intensity_stats.json")
cal = load_json(d.root / "calibration.json")
model = keras.models.load_model(d.checkpoints / "clinical_final.keras")
probe = joblib.load(require(d.probe / "behavioral_integrity_probe.joblib", "04_fit_probe.py"))
ext = d.tables / "stress_trajectory_scores_extended.csv"
scores = pd.read_csv(ext if ext.exists() else d.tables / "stress_trajectory_scores.csv")
stress_lat = np.load(d.latents / "stress_latents.npz")["latents"]
test = idx[idx.split == "test"].reset_index(drop=True)
if a.max_sources:
    test = test.head(a.max_sources)
V_ = cfg.trajectory_visits
info = {"backbone": getattr(cfg, "backbone", "resnet50"), "seed": cfg.seed, "n_test_maps": len(test)}

# ------------------------------------------------------------------ R5
if a.skip != "progression":
    rng = np.random.default_rng(cfg.seed + 900)
    fams = families_for(cfg)
    metas, lats, logs, quals = [], [], [], []
    for _, row in test.iterrows():
        clean = normalize_map_01(load_rnflt_map(row.path), stats)
        images, recs = [], []
        for noise in ("without noise", "with repeat noise"):
            kinds = [(name, "progression", spec) for name, spec in V.PROGRESSION_VARIANTS.items()]
            if noise == "with repeat noise":
                kinds += [(f, "technical", None) for f in fams]
            for name, category, spec in kinds:
                centre = rng.uniform(-np.pi, np.pi)
                for v in range(V_):
                    sev = v / max(V_ - 1, 1)
                    loss = 0.0
                    if v == 0:
                        img = clean
                    elif category == "progression":
                        img, loss = V.apply_progression(clean, spec[0], spec[1], sev, centre, stats)
                    else:
                        img = apply_corruption(clean, name, sev, rng, stats)
                    if v > 0 and noise == "with repeat noise":
                        img = apply_nominal_repeat(img, rng, 1.0)
                    images.append(img)
                    recs.append({"trajectory_id": f"{row.sample_id}__{name}__{noise}", "sample_id": row.sample_id, "patient_id": row.patient_id,
                                 "visit": v, "time_gap": 1.0, "severity": sev, "variant": name, "noise": noise, "category": category,
                                 "corruption": name, "is_anomaly": int(v > 0 and category == "technical"), "loss_um": loss,
                                 "clinical_label": int(row[target])})
        z, lg = infer_images(model, images, cfg)
        metas += recs; lats.append(z.astype(np.float32)); logs.append(lg)
        quals.append(np.asarray([list(quality_features(im).values()) for im in images], float))
    meta = pd.DataFrame(metas)
    sc = score_from_arrays(meta, np.concatenate(lats), np.concatenate(logs), np.concatenate(quals), probe, cal["temperature"], cal["decision_threshold"])
    base = sc[sc.visit == 0].set_index("trajectory_id").probability
    sc["baseline_probability"] = sc.trajectory_id.map(base)
    keep = [c for c in sc.columns if c not in ("mahalanobis", "isolation_raw")]
    save_table(sc[keep], out / "progression_noise_scores.csv")
    fu = sc[sc.visit > 0]
    prog = fu[fu.category == "progression"]
    ev = scores[eval_mask(scores)]
    nominal_fu = ev[ev.is_anomaly == 0]                       # benign repeats (saved run)
    tech = pd.concat([ev[ev.is_anomaly == 1].assign(noise="without noise"),
                      fu[fu.category == "technical"]])
    summ = V.progression_summary(prog, nominal_fu, tech, probe.warning_threshold)
    save_table(summ, out / "progression_noise_summary.csv")
    print(summ.round(3).to_string(), flush=True)
    info["progression_minutes"] = round((time.time() - t0) / 60, 1)

# ------------------------------------------------------------------ R6
if a.skip != "recalibration":
    val = idx[idx.split == "val"].reset_index(drop=True)
    ev_mask = eval_mask(scores)
    tech_fu = ev_mask & (scores.is_anomaly == 1).to_numpy()
    nom_fu = ev_mask & (scores.is_anomaly == 0).to_numpy()
    rows = []
    for k in (0.5, 1.0, 2.0, 3.0):
        vk = create_nominal_pairs(val, stats, model, dataclasses.replace(cfg, repeat_scale=k, seed=cfg.seed + 700))
        tk = create_nominal_pairs(test, stats, model, dataclasses.replace(cfg, repeat_scale=k, seed=cfg.seed + 800))
        for mode in ("fixed (development thresholds)", "thresholds recalibrated", "thresholds and change reference recalibrated"):
            pr = probe if mode.startswith("fixed") else V.recalibrated_probe(probe, vk, replace_reference=mode.startswith("thresholds and"))
            comp = pr.component_risks(tk["repeat_latents"], tk["repeat_quality"], previous_latents=tk["clean_latents"])
            b = pr.bis_from_components(comp)
            sb = scores.bis.to_numpy() if mode.startswith("fixed") else V.rescore_stress(pr, scores, stress_lat)
            rows.append({"repeat_scale": k, "mode": mode, "watch_threshold": pr.warning_threshold,
                         "far_watch": float(np.mean(b < pr.warning_threshold)), "far_critical": float(np.mean(b < pr.critical_threshold)),
                         "sensitivity_watch_saved_perturbed": float(np.mean(sb[tech_fu] < pr.warning_threshold)),
                         "far_watch_saved_nominal_scale1": float(np.mean(sb[nom_fu] < pr.warning_threshold))})
        print(pd.DataFrame(rows[-3:]).round(3).to_string(), flush=True)
    save_table(pd.DataFrame(rows), out / "site_recalibration.csv")

info["runtime_min"] = round((time.time() - t0) / 60, 1)
save_json(info, out / "revision_inference_info.json")
print(f"Revision inference written to {out} in {info['runtime_min']} min")
