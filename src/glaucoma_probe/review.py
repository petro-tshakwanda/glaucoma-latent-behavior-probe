"""Additional analyses requested during internal review (v1.2.0).

All analyses re-use what a finished run already saved (latents, scores, nominal
pairs, the fitted probe and the calibration). Nothing is retrained and no image is
regenerated, so they run on a CPU in minutes.

  A  sensitivity of the BIS to the PCA dimension d (including no PCA)
  B  observability of each perturbation family at several levels of the pipeline
     (input-quality descriptors, raw latent, PCA space, PCA residual, BIS, output)
  C  observed false-alert rates with patient-level bootstrap CIs, for BIS thresholds
     alone and for the full alert policy (uncertainty and persistence escalation)
  D  contribution of the quality component per perturbation family
  E  timing: alert versus first prediction change and first prediction error
  F  predictive entropy after isotonic recalibration and without temperature scaling
  G  operating profile of the run (thresholds, nominal BIS spread, latent spectrum)
  H  non-compensatory aggregation (maximum component risk) versus the weighted BIS
"""
from __future__ import annotations

import copy
from dataclasses import replace, is_dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .evaluate import safe_auc, sensitivity_at_fpr
from .probe import BehavioralIntegrityProbe, cosine_distance_rows, empirical_percentile

SCHEMES = {"state_only": {"state_risk": 1.0}, "state_plus_change": {"state_risk": 0.72, "delta_risk": 0.28},
           "state_plus_quality": {"state_risk": 0.87, "quality_risk": 0.13},
           "full_bis": {"state_risk": 0.65, "delta_risk": 0.25, "quality_risk": 0.10}}
TARGETS = (0.01, 0.025, 0.05, 0.10, 0.15)


# ------------------------------------------------------------------ helpers
def previous_index(scores: pd.DataFrame) -> np.ndarray:
    """Row index of the previous visit of the same trajectory (-1 for first visits)."""
    prev = np.full(len(scores), -1, dtype=int)
    for _, g in scores.groupby("trajectory_id", sort=False):
        idx = g.sort_values("visit").index.to_numpy()
        prev[idx[1:]] = idx[:-1]
    return prev


def weighted_risk(comp: pd.DataFrame, weights: dict[str, float]) -> np.ndarray:
    m = comp[list(weights)].to_numpy(float)
    w = np.array(list(weights.values()), float)
    return np.nansum(m * w, axis=1) / np.clip(np.sum(np.isfinite(m) * w, axis=1), 1e-8, None)


def eval_mask(scores: pd.DataFrame) -> np.ndarray:
    """Follow-up visits of nominal and technical trajectories (progression excluded)."""
    cat = scores["category"] if "category" in scores else pd.Series("technical", index=scores.index)
    return ((scores.visit > 0) & (cat != "progression")).to_numpy()


def _cfg_with(cfg, **kw):
    if is_dataclass(cfg):
        return replace(cfg, **kw)
    c = copy.copy(cfg)
    for k, v in kw.items():
        setattr(c, k, v)
    return c


class ProbeVariant(BehavioralIntegrityProbe):
    """The probe with d principal components, or with no PCA (d=None: standardized latent)."""

    def __init__(self, cfg, d: int | None):
        super().__init__(_cfg_with(cfg, pca_components=d if d else 1))
        self.d = d

    def _project_fit(self, latents):
        x = self.scaler.fit_transform(latents)
        if self.d is None:
            self.pca = "identity"
            return x
        return super()._project_fit(latents)

    def project(self, latents):
        if self.d is None:
            return self.scaler.transform(latents)
        return super().project(latents)

    def _state_raw(self, u):
        c = u - self.covariance.location_
        mahal = np.sqrt(np.clip(np.sum((c @ self.covariance.precision_) * c, axis=1), 0, None))
        return mahal, -self.isolation.score_samples(u)

    def explained_variance(self) -> float:
        return 1.0 if self.d is None else float(self.pca.explained_variance_ratio_.sum())


def fit_variant(cfg, train, d):
    return ProbeVariant(cfg, d).fit(train["clean_latents"], train["repeat_latents"],
                                    train["clean_quality"], train["repeat_quality"])


def variant_components(p: ProbeVariant, latents, prev_latents, has_prev, quality_risk) -> pd.DataFrame:
    """State and change risks of a variant; the quality risk does not depend on the projection and is reused."""
    u = p.project(latents)
    mahal, iso = p._state_raw(u)
    state = 0.5 * empirical_percentile(mahal, p.reference["mahal"]) + 0.5 * empirical_percentile(iso, p.reference["isolation"])
    delta = np.full(len(latents), np.nan)
    if prev_latents is not None:
        up = p.project(prev_latents)
        d_l2 = np.linalg.norm(u - up, axis=1)
        d_cos = cosine_distance_rows(u, up)
        delta = 0.6 * empirical_percentile(d_l2, p.reference["delta_l2"]) + 0.4 * empirical_percentile(d_cos, p.reference["delta_cos"])
        delta[~has_prev] = np.nan
    return pd.DataFrame({"state_risk": state, "delta_risk": delta, "quality_risk": quality_risk, "mahalanobis": mahal})


def val_nominal_bis(p, val, quality_risk_clean, quality_risk_rep, weights=SCHEMES["full_bis"]):
    c0 = variant_components(p, val["clean_latents"], None, None, quality_risk_clean)
    c1 = variant_components(p, val["repeat_latents"], val["clean_latents"], np.ones(len(val["clean_latents"]), bool), quality_risk_rep)
    return 100 * (1 - np.concatenate([weighted_risk(c0, weights), weighted_risk(c1, weights)]))


def detection_summary(y, risk, nominal_mask_fu, bis, tau_w) -> dict:
    return {"roc_auc": safe_auc(y, risk), "sens_at_5fpr": sensitivity_at_fpr(y, risk, 0.05),
            "far_at_watch": float(np.mean(bis[nominal_mask_fu] < tau_w)),
            "sens_at_watch": float(np.mean(bis[(y == 1)] < tau_w)) if (y == 1).any() else np.nan}


# ------------------------------------------------------------------ A: PCA dimension
def pca_dimension_sensitivity(cfg, probe, scores, stress_lat, train, val, dims=(8, 16, 32, 48, 64, 128, 256, None)):
    prev = previous_index(scores)
    has_prev = prev >= 0
    prev_lat = stress_lat.copy()
    prev_lat[has_prev] = stress_lat[prev[has_prev]]
    qv0 = probe.component_risks(val["clean_latents"], val["clean_quality"])["quality_risk"].to_numpy()
    qv1 = probe.component_risks(val["repeat_latents"], val["repeat_quality"])["quality_risk"].to_numpy()
    m = eval_mask(scores)
    ev = scores[m]
    y = ev.is_anomaly.to_numpy(int)
    nom_fu = (ev.is_anomaly == 0).to_numpy()
    drift = (ev.corruption == "intensity_drift").to_numpy()
    rows, kept = [], {}
    for d in dims:
        if d is not None and d >= min(len(train["clean_latents"]) - 1, stress_lat.shape[1]):
            continue
        p = fit_variant(cfg, train, d)
        comp = variant_components(p, stress_lat, prev_lat, has_prev, scores["quality_risk"].to_numpy())
        bis = 100 * (1 - weighted_risk(comp, SCHEMES["full_bis"]))
        vb = val_nominal_bis(p, val, qv0, qv1)
        tau_w = float(np.quantile(vb, cfg.warning_nominal_fpr))
        r = 1 - bis[m] / 100
        row = {"d": "none" if d is None else int(d), "explained_variance": p.explained_variance(), "watch_threshold": tau_w}
        row.update(detection_summary(y, r, nom_fu, bis[m], tau_w))
        row["state_only_auroc"] = safe_auc(y, comp.state_risk.to_numpy()[m])
        row["state_only_sens_at_5fpr"] = sensitivity_at_fpr(y, comp.state_risk.to_numpy()[m])
        sel = drift | nom_fu
        row["intensity_drift_auroc"] = safe_auc(y[sel], r[sel]) if drift.any() else np.nan
        row["intensity_drift_sens_at_5fpr"] = sensitivity_at_fpr(y[sel], r[sel]) if drift.any() else np.nan
        if d == cfg.pca_components:
            row["max_abs_bis_diff_vs_saved"] = float(np.nanmax(np.abs(bis - scores.bis.to_numpy())))
        rows.append(row)
        kept[row["d"]] = (p, comp)
    return pd.DataFrame(rows), kept


# ------------------------------------------------------------------ B: observability by family
def observability_by_family(scores, stress_lat, kept, probe):
    prev = previous_index(scores)
    has_prev = prev >= 0
    m = eval_mask(scores)
    out = {}
    p_none = kept.get("none", (None, None))
    if p_none[0] is not None:
        out["raw_latent_mahalanobis"] = p_none[1]["mahalanobis"].to_numpy()
        xs = p_none[0].project(stress_lat)
        ch = np.full(len(scores), np.nan)
        ch[has_prev] = np.linalg.norm(xs[has_prev] - xs[prev[has_prev]], axis=1)
        out["raw_latent_change"] = ch
    xs_std = probe.scaler.transform(stress_lat)
    recon = probe.pca.inverse_transform(probe.pca.transform(xs_std))
    out["pca_residual"] = np.linalg.norm(xs_std - recon, axis=1)
    out["pca_mahalanobis"] = scores["mahalanobis"].to_numpy()
    out["state_risk"] = scores["state_risk"].to_numpy()
    out["change_risk"] = scores["delta_risk"].to_numpy()
    out["quality_risk"] = scores["quality_risk"].to_numpy()
    out["bis_risk"] = scores["risk_score"].to_numpy()
    if "knn_distance" in scores:
        out["knn_distance"] = scores["knn_distance"].to_numpy()
    lc = np.full(len(scores), np.nan)
    lc[has_prev] = np.abs(scores.logit.to_numpy()[has_prev] - scores.logit.to_numpy()[prev[has_prev]])
    out["output_logit_change"] = lc
    out["predictive_entropy"] = scores["uncertainty_entropy"].to_numpy()
    ev = scores[m]
    nom = (ev.is_anomaly == 0).to_numpy()
    rows = []
    for fam in sorted(ev.loc[ev.is_anomaly == 1, "corruption"].unique()):
        sel = nom | (ev.corruption == fam).to_numpy()
        y = ev.is_anomaly.to_numpy(int)[sel]
        for name, v in out.items():
            vv = v[m][sel]
            rows.append({"family": fam, "score": name, "roc_auc": safe_auc(y, vv), "sens_at_5fpr": sensitivity_at_fpr(y, vv)})
    for name, v in out.items():
        y = ev.is_anomaly.to_numpy(int)
        rows.append({"family": "all", "score": name, "roc_auc": safe_auc(y, v[m]), "sens_at_5fpr": sensitivity_at_fpr(y, v[m])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ C: false alerts with CIs, BIS vs policy
def policy_levels(bis, unc, tids, tau_w, tau_c, tau_u, cascade: bool) -> np.ndarray:
    """Alert policy. cascade=True reproduces probe.alert_levels (persistence evaluated on the running levels);
    cascade=False applies persistence to BIS flags only (two of the current and two previous visits below tau_w)."""
    flag = bis < tau_w
    lev = np.full(len(bis), "normal", dtype=object)
    lev[flag] = "watch"
    lev[(bis < tau_c) | (flag & (unc >= tau_u))] = "alert"
    frame = pd.DataFrame({"tid": tids})
    for _, g in frame.groupby("tid", sort=False):
        idx = g.index.to_numpy()
        base = np.isin(lev[idx], ["watch", "alert"]) if not cascade else None
        for pos, gi in enumerate(idx):
            lo = max(0, pos - 2)
            n = np.sum(np.isin(lev[idx[lo:pos + 1]], ["watch", "alert"])) if cascade else np.sum(base[lo:pos + 1])
            if n >= 2:
                lev[gi] = "alert"
    return lev


def _cluster_rate_ci(flags: np.ndarray, clusters: np.ndarray, iters: int, seed: int) -> tuple[float, float, float]:
    df = pd.DataFrame({"c": clusters, "f": flags.astype(float)}).groupby("c").f.agg(["sum", "count"])
    s, n = df["sum"].to_numpy(), df["count"].to_numpy()
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(s), size=(iters, len(s)))
    boots = s[pick].sum(1) / np.clip(n[pick].sum(1), 1, None)
    return float(s.sum() / max(n.sum(), 1)), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def false_alerts_with_ci(scores, probe, val_bis, iters=1000, seed=2026):
    s = scores.sort_values(["trajectory_id", "visit"], kind="stable")
    s = s[(s["category"] != "progression") if "category" in s else np.ones(len(s), bool)].reset_index(drop=True)
    bis, unc, tids = s.bis.to_numpy(), s.uncertainty_entropy.to_numpy(), s.trajectory_id.astype(str).to_numpy()
    tau_w, tau_c, tau_u = probe.warning_threshold, probe.critical_threshold, probe.uncertainty_escalation_threshold
    lev_c = policy_levels(bis, unc, tids, tau_w, tau_c, tau_u, cascade=True)
    lev_n = policy_levels(bis, unc, tids, tau_w, tau_c, tau_u, cascade=False)
    fu = (s.visit > 0).to_numpy()
    nom, pert = fu & (s.is_anomaly == 0).to_numpy(), fu & (s.is_anomaly == 1).to_numpy()
    pid = s.patient_id.astype(str).to_numpy()
    rules = {f"BIS < q{t:g}": bis < float(np.quantile(val_bis, t)) for t in TARGETS}
    rules.update({"policy (as run): watch or alert": lev_c != "normal", "policy (as run): alert": lev_c == "alert",
                  "policy (non-cascading persistence): watch or alert": lev_n != "normal",
                  "policy (non-cascading persistence): alert": lev_n == "alert",
                  "escalation by uncertainty only": (bis < tau_w) & (unc >= tau_u)})
    rows = []
    for name, f in rules.items():
        far, flo, fhi = _cluster_rate_ci(f[nom], pid[nom], iters, seed)
        sen, slo, shi = _cluster_rate_ci(f[pert], pid[pert], iters, seed + 1)
        rows.append({"rule": name, "far": far, "far_ci_low": flo, "far_ci_high": fhi,
                     "sensitivity": sen, "sens_ci_low": slo, "sens_ci_high": shi, "n_nominal": int(nom.sum()), "n_perturbed": int(pert.sum())})
    out = pd.DataFrame(rows)
    out.insert(1, "target", [*TARGETS] + [np.nan] * (len(out) - len(TARGETS)))
    agreement = float(np.mean(lev_c == s.alert_level.to_numpy())) if "alert_level" in s else np.nan
    return out, agreement


# ------------------------------------------------------------------ D: quality component per family
def ablation_by_family(scores):
    m = eval_mask(scores)
    ev = scores[m]
    comp = ev[["state_risk", "delta_risk", "quality_risk"]]
    nom = (ev.is_anomaly == 0).to_numpy()
    rows = []
    fams = ["all"] + sorted(ev.loc[ev.is_anomaly == 1, "corruption"].unique())
    for fam in fams:
        sel = np.ones(len(ev), bool) if fam == "all" else nom | (ev.corruption == fam).to_numpy()
        y = ev.is_anomaly.to_numpy(int)[sel]
        for name, w in SCHEMES.items():
            r = weighted_risk(comp, w)[sel]
            rows.append({"family": fam, "scheme": name, "roc_auc": safe_auc(y, r), "sens_at_5fpr": sensitivity_at_fpr(y, r)})
        rows.append({"family": fam, "scheme": "quality_only", "roc_auc": safe_auc(y, comp.quality_risk.to_numpy()[sel]),
                     "sens_at_5fpr": sensitivity_at_fpr(y, comp.quality_risk.to_numpy()[sel])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ E: timing against prediction change and error
def timing_categories(scores, warning_threshold):
    thr = 1 - warning_threshold / 100
    corr = scores.corruption.astype(str)
    tech = scores[(corr != "nominal") & ~corr.str.startswith("progression")]
    recs = []
    for tid, g in tech.groupby("trajectory_id", sort=False):
        g = g.sort_values("visit")
        fu = g[g.visit > 0]
        a = fu.loc[fu.risk_score >= thr, "visit"]
        base_pred, base_err = int(g.prediction.iloc[0]), int(g.prediction_error.iloc[0])
        flip = fu.loc[fu.prediction != base_pred, "visit"]
        err = fu.loc[fu.prediction_error == 1, "visit"]
        recs.append({"trajectory_id": tid, "family": g.corruption.iloc[0], "baseline_error": base_err,
                     "first_alert": a.min() if len(a) else np.nan, "first_flip": flip.min() if len(flip) else np.nan,
                     "first_error": err.min() if len(err) else np.nan})
    t = pd.DataFrame(recs)
    rows = []
    for event, sub in (("prediction_change", t), ("prediction_error", t), ("new_prediction_error", t[t.baseline_error == 0])):
        col = "first_flip" if event == "prediction_change" else "first_error"
        a, e = sub.first_alert, sub[col]
        both = a.notna() & e.notna()
        lead = (e - a)[both]
        n = max(len(sub), 1)
        rows.append({"event": event, "n_trajectories": len(sub),
                     "alert_before_event": float(((lead > 0).sum()) / n), "alert_same_visit": float(((lead == 0).sum()) / n),
                     "alert_after_event": float(((lead < 0).sum()) / n), "event_without_alert": float((a.isna() & e.notna()).sum() / n),
                     "alert_without_event": float((a.notna() & e.isna()).sum() / n), "neither": float((a.isna() & e.isna()).sum() / n),
                     "median_lead_when_both": float(lead.median()) if len(lead) else np.nan,
                     "share_alert_not_later_given_both": float((lead >= 0).mean()) if len(lead) else np.nan})
    return pd.DataFrame(rows), t


# ------------------------------------------------------------------ F: entropy under other calibrations
def entropy_calibrations(scores, val_pred, temperature):
    from sklearn.isotonic import IsotonicRegression
    from .model import binary_entropy, sigmoid
    m = eval_mask(scores)
    ev = scores[m]
    y = ev.is_anomaly.to_numpy(int)
    p_t = sigmoid(ev.logit.to_numpy() / temperature)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(sigmoid(val_pred.logit.to_numpy() / temperature), val_pred.label.to_numpy())
    p_iso = np.clip(iso.predict(p_t), 1e-6, 1 - 1e-6)
    p_raw = sigmoid(ev.logit.to_numpy())
    variants = {"temperature (as reported)": binary_entropy(p_t), "uncalibrated sigmoid": binary_entropy(p_raw),
                "isotonic": binary_entropy(p_iso)}
    drift = (ev.corruption == "intensity_drift").to_numpy() | (ev.is_anomaly == 0).to_numpy()
    rows = []
    for k, v in variants.items():
        rows.append({"calibration": k, "roc_auc": safe_auc(y, v), "sens_at_5fpr": sensitivity_at_fpr(y, v),
                     "spearman_with_bis_risk": float(stats.spearmanr(v, ev.risk_score, nan_policy="omit").statistic),
                     "mean_entropy_nominal": float(np.mean(v[y == 0])), "mean_entropy_perturbed": float(np.mean(v[y == 1]))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ G: operating profile
def operating_profile(scores, probe, val_bis, train) -> dict:
    m = eval_mask(scores)
    nom_fu = scores[m & (scores.is_anomaly == 0).to_numpy()].bis.to_numpy()
    x = probe.scaler.transform(train["clean_latents"])
    ev_ = np.linalg.svd(x - x.mean(0), compute_uv=False) ** 2
    pr = float(ev_.sum() ** 2 / np.sum(ev_ ** 2))
    ks = stats.ks_2samp(val_bis, nom_fu)
    return {"latent_dim": int(train["clean_latents"].shape[1]), "pca_components": int(probe.pca.n_components_),
            "pca_explained_variance": float(probe.pca.explained_variance_ratio_.sum()), "latent_participation_ratio": pr,
            "watch_threshold": probe.warning_threshold, "critical_threshold": probe.critical_threshold,
            "val_nominal_bis_median": float(np.median(val_bis)), "val_nominal_bis_iqr": float(np.subtract(*np.quantile(val_bis, [0.75, 0.25]))),
            "test_nominal_followup_bis_median": float(np.median(nom_fu)),
            "test_nominal_followup_bis_iqr": float(np.subtract(*np.quantile(nom_fu, [0.75, 0.25]))),
            "ks_val_vs_test_nominal": float(ks.statistic), "ks_p": float(ks.pvalue),
            "far_at_watch": float(np.mean(nom_fu < probe.warning_threshold))}


# ------------------------------------------------------------------ H: aggregation
def aggregation_comparison(scores, probe, val, val_bis):
    m = eval_mask(scores)
    ev = scores[m]
    y = ev.is_anomaly.to_numpy(int)
    comp = ev[["state_risk", "delta_risk", "quality_risk"]]
    c0 = probe.component_risks(val["clean_latents"], val["clean_quality"])
    c1 = probe.component_risks(val["repeat_latents"], val["repeat_quality"], previous_latents=val["clean_latents"])
    vmax = np.concatenate([np.nanmax(c0[["state_risk", "delta_risk", "quality_risk"]].to_numpy(), 1),
                           np.nanmax(c1[["state_risk", "delta_risk", "quality_risk"]].to_numpy(), 1)])
    rmax = np.nanmax(comp.to_numpy(float), 1)
    rbis = ev.risk_score.to_numpy()
    nom = y == 0
    rows = []
    for name, r, ref in (("weighted mean (BIS)", rbis, 1 - val_bis / 100), ("maximum component risk", rmax, vmax)):
        thr = float(np.quantile(ref, 1 - 0.10))
        rows.append({"aggregation": name, "roc_auc": safe_auc(y, r), "sens_at_5fpr": sensitivity_at_fpr(y, r),
                     "far_at_10pct_target": float(np.mean(r[nom] > thr)), "sens_at_10pct_target": float(np.mean(r[~nom] > thr))})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ I: quality risk as a separate alert rule
def quality_rule(scores, probe, val, val_bis, target=0.10, quality_budgets=(0.025, 0.05), iters=1000, seed=2026):
    """Flag an acquisition if BIS < tau_b OR quality risk > tau_q. tau_q is the (1 - budget) quantile of the nominal
    validation quality risk; tau_b is then the largest BIS threshold whose combined nominal validation FAR stays <= target.
    Evaluated on test follow-ups (nominal and technical), against the BIS alone at the same target."""
    qv = np.concatenate([probe.component_risks(val["clean_latents"], val["clean_quality"])["quality_risk"].to_numpy(),
                         probe.component_risks(val["repeat_latents"], val["repeat_quality"])["quality_risk"].to_numpy()])
    m = eval_mask(scores)
    ev = scores[m].reset_index(drop=True)
    nom, pert = (ev.is_anomaly == 0).to_numpy(), (ev.is_anomaly == 1).to_numpy()
    pid = ev.patient_id.astype(str).to_numpy()
    fams = sorted(ev.loc[pert, "corruption"].unique())
    rules = {"BIS alone": (float(np.quantile(val_bis, target)), np.inf)}
    for b in quality_budgets:
        tq = float(np.quantile(qv, 1 - b))
        cand = np.sort(np.unique(val_bis))
        ok = [t for t in cand if np.mean((val_bis < t) | (qv > tq)) <= target]
        rules[f"BIS or quality ({100 * b:g}% of budget to quality)"] = (max(ok) if ok else -np.inf, tq)
    rows = []
    for name, (tb, tq) in rules.items():
        flag = (ev.bis.to_numpy() < tb) | (ev.quality_risk.to_numpy() > tq)
        far, flo, fhi = _cluster_rate_ci(flag[nom], pid[nom], iters, seed)
        row = {"rule": name, "bis_threshold": tb, "quality_threshold": tq if np.isfinite(tq) else np.nan,
               "val_far": float(np.mean((val_bis < tb) | (qv > tq))), "far": far, "far_ci_low": flo, "far_ci_high": fhi,
               "sensitivity": float(flag[pert].mean())}
        for f in fams:
            row[f"sens_{f}"] = float(flag[pert & (ev.corruption == f).to_numpy()].mean())
        rows.append(row)
    return pd.DataFrame(rows)
