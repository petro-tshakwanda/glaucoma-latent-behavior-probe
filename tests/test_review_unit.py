"""Unit tests of the review analyses (step 16) on synthetic latents (no TensorFlow needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from glaucoma_probe import review as R  # noqa: E402
from glaucoma_probe.config import ExperimentConfig  # noqa: E402
from glaucoma_probe.perturb import score_from_arrays  # noqa: E402
from glaucoma_probe.probe import BehavioralIntegrityProbe  # noqa: E402


def _setup():
    rng = np.random.default_rng(1)
    cfg = ExperimentConfig(pca_components=8, isolation_estimators=50)
    p = 32

    def pairs(n):
        z = rng.normal(size=(n, p)); q = rng.normal(size=(n, 4))
        return {"clean_latents": z, "repeat_latents": z + rng.normal(scale=0.05, size=z.shape),
                "clean_quality": q, "repeat_quality": q + rng.normal(scale=0.05, size=q.shape),
                "clean_logits": rng.normal(size=n), "repeat_logits": rng.normal(size=n)}
    train, val = pairs(200), pairs(60)
    probe = BehavioralIntegrityProbe(cfg).fit(train["clean_latents"], train["repeat_latents"], train["clean_quality"], train["repeat_quality"])
    c0 = probe.component_risks(val["clean_latents"], val["clean_quality"])
    c1 = probe.component_risks(val["repeat_latents"], val["repeat_quality"], previous_latents=val["clean_latents"])
    val_bis = np.concatenate([probe.bis_from_components(c0), probe.bis_from_components(c1)])
    probe.calibrate_alerts(val_bis, rng.random(len(val_bis)))
    recs, lats, quals = [], [], []
    for s in range(20):
        base = rng.normal(size=p)
        for kind in ("nominal", "intensity_drift", "occlusion"):
            for v in range(6):
                shift = 0 if kind == "nominal" or v == 0 else (0.3 if kind == "intensity_drift" else 1.5) * v
                lats.append(base + rng.normal(scale=0.05, size=p) + shift); quals.append(rng.normal(size=4))
                recs.append({"trajectory_id": f"s{s}_{kind}", "patient_id": f"s{s}", "visit": v, "time_gap": 1.0,
                             "corruption": kind, "category": "nominal" if kind == "nominal" else "technical",
                             "severity": v / 5, "is_anomaly": int(kind != "nominal" and v > 0), "clinical_label": s % 2})
    meta = pd.DataFrame(recs); lat = np.asarray(lats); qual = np.asarray(quals)
    scores = score_from_arrays(meta, lat, rng.normal(size=len(meta)), qual, probe, 1.0, 0.5)
    return cfg, probe, scores, lat, train, val, val_bis


def test_review_analyses_run_and_reproduce_saved_bis():
    cfg, probe, scores, lat, train, val, val_bis = _setup()
    tab, kept = R.pca_dimension_sensitivity(cfg, probe, scores, lat, train, val, dims=(4, 8, None))
    assert set(tab.d.astype(str)) == {"4", "8", "none"}
    assert tab.loc[tab.d.astype(str) == "8", "max_abs_bis_diff_vs_saved"].iloc[0] < 1e-9
    assert tab.roc_auc.between(0, 1).all()
    obs = R.observability_by_family(scores, lat, kept, probe)
    assert {"quality_risk", "raw_latent_mahalanobis", "pca_residual", "bis_risk"} <= set(obs.score)
    far, agree = R.false_alerts_with_ci(scores, probe, val_bis, iters=200)
    assert agree == 1.0  # the cascading policy reproduces probe.alert_levels exactly
    assert (far.far_ci_low <= far.far + 1e-12).all() and (far.far <= far.far_ci_high + 1e-12).all()
    timing, _ = R.timing_categories(scores, probe.warning_threshold)
    shares = timing[["alert_before_event", "alert_same_visit", "alert_after_event", "event_without_alert", "alert_without_event", "neither"]].sum(axis=1)
    assert np.allclose(shares, 1.0)
    assert len(R.ablation_by_family(scores)) == 3 * 5
    assert len(R.aggregation_comparison(scores, probe, val, val_bis)) == 2
    q = R.quality_rule(scores, probe, val, val_bis, iters=100)
    assert len(q) == 3 and (q.val_far <= 0.10 + 1e-9).iloc[1:].all() and "sens_intensity_drift" in q
    prof = R.operating_profile(scores, probe, val_bis, train)
    assert prof["latent_dim"] == 32 and prof["latent_participation_ratio"] >= 1


def test_non_cascading_persistence_does_not_latch():
    bis = np.array([90, 10, 10, 90, 90, 90.0]); unc = np.zeros(6); tids = np.array(["a"] * 6)
    casc = R.policy_levels(bis, unc, tids, 20, 5, 1, cascade=True)
    flat = R.policy_levels(bis, unc, tids, 20, 5, 1, cascade=False)
    assert list(casc) == ["normal", "watch", "alert", "alert", "alert", "alert"]  # latches once two flags occur
    assert list(flat) == ["normal", "watch", "alert", "alert", "normal", "normal"]
