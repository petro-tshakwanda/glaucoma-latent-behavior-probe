"""Analyses added in response to the peer review of the manuscript (v1.3.0).

CPU analyses (re-use what a finished run saved; no retraining, no image regenerated):
  R1  paired comparison of the BIS with simpler detectors under identical conditions:
      AUROC, sensitivity at 5% FPR, and operating points calibrated on nominal validation
      data (observed false-alert rate, sensitivity, sensitivity at the first perturbed visit),
      with paired patient-cluster bootstrap CIs of the differences
  R2  reliability of the alert calibration: calibration-set composition (clean + repeat,
      repeat only, clean only) and calibration-set size
  R3  early-warning evidence: trajectory accounting for the lead-time figure, and the risk of
      a new prediction error at the next visit given an alert at the current visit
  R4  component attribution of every alert (which component drove it)

Inference analyses (need the frozen model and the maps; no retraining):
  R5  simulated structural progression with and without repeat-scan acquisition noise, and
      sensitivity of the results to the thinning parameters
  R6  site recalibration under larger repeat-scan variability (thresholds, and thresholds
      plus change-risk reference, re-estimated from repeat pairs at that variability)
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler

from .evaluate import knn_distance, safe_auc, sensitivity_at_fpr
from .probe import cosine_distance_rows, empirical_percentile
from .review import eval_mask, previous_index

FULL_W = {"state_risk": 0.65, "delta_risk": 0.25, "quality_risk": 0.10}


def _entropy_from_logits(logits, temperature):
    p = 1 / (1 + np.exp(-np.asarray(logits, float) / temperature))
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def _bis(comp: pd.DataFrame, w=FULL_W) -> np.ndarray:
    m = comp[list(w)].to_numpy(float)
    ww = np.array(list(w.values()))
    agg = np.nansum(m * ww, axis=1) / np.clip(np.sum(np.isfinite(m) * ww, axis=1), 1e-8, None)
    return 100 * (1 - np.clip(agg, 0, 1))


def pca_residual(probe, latents) -> np.ndarray:
    x = probe.scaler.transform(latents)
    rec = probe.pca.inverse_transform(probe.pca.transform(x))
    return np.linalg.norm(x - rec, axis=1)


class FullLatentMahalanobis:
    """Mahalanobis distance in the full standardized latent space (Lee et al., 2018), Ledoit-Wolf shrinkage."""

    def fit(self, z):
        self.sc = StandardScaler().fit(z)
        self.cov = LedoitWolf().fit(self.sc.transform(z))
        return self

    def score(self, z):
        c = self.sc.transform(z) - self.cov.location_
        return np.sqrt(np.clip(np.sum((c @ self.cov.precision_) * c, axis=1), 0, None))


# ------------------------------------------------------------------ R1: paired comparison with simpler detectors
def comparator_scores(scores, stress_lat, probe, train, val, temperature):
    """{name: (score on every stress row, score on the nominal validation acquisitions)}.
    Higher = more abnormal. Validation acquisitions = clean maps then their benign repeats,
    in the order used to calibrate the published thresholds."""
    vc, vr = val["clean_latents"], val["repeat_latents"]
    n = len(vc)
    vcomp0 = probe.component_risks(vc, val["clean_quality"])
    vcomp1 = probe.component_risks(vr, val["repeat_quality"], previous_latents=vc)
    val_bis = np.concatenate([_bis(vcomp0), _bis(vcomp1)])
    out = {"BIS (proposed)": (scores.risk_score.to_numpy(), 1 - val_bis / 100),
           "State risk": (scores.state_risk.to_numpy(), np.concatenate([vcomp0.state_risk, vcomp1.state_risk])),
           "Mahalanobis, PCA space": (scores.mahalanobis.to_numpy(), np.concatenate([vcomp0.mahalanobis, vcomp1.mahalanobis]))}
    full = FullLatentMahalanobis().fit(train["clean_latents"])
    out["Mahalanobis, full latent"] = (full.score(stress_lat), np.concatenate([full.score(vc), full.score(vr)]))
    out["PCA residual"] = (pca_residual(probe, stress_lat), np.concatenate([pca_residual(probe, vc), pca_residual(probe, vr)]))
    out["Deep k-NN"] = (knn_distance(probe, train["clean_latents"], stress_lat),
                        knn_distance(probe, train["clean_latents"], np.vstack([vc, vr])))
    out["Predictive entropy"] = (scores.uncertainty_entropy.to_numpy(),
                                 np.concatenate([_entropy_from_logits(val["clean_logits"], temperature),
                                                 _entropy_from_logits(val["repeat_logits"], temperature)]))
    # exploratory: state risk that also includes the PCA residual (information outside the 48 components)
    ref_res = pca_residual(probe, train["clean_latents"])
    def _state_res(comp, lat):
        return (2 * comp.state_risk.to_numpy() + empirical_percentile(pca_residual(probe, lat), ref_res)) / 3
    c_stress = scores[["state_risk", "delta_risk", "quality_risk"]].copy()
    c_stress["state_risk"] = _state_res(scores, stress_lat)
    v0, v1 = vcomp0.copy(), vcomp1.copy()
    v0["state_risk"] = _state_res(vcomp0, vc); v1["state_risk"] = _state_res(vcomp1, vr)
    out["BIS with residual (exploratory)"] = (1 - _bis(c_stress) / 100, np.concatenate([1 - _bis(v0) / 100, 1 - _bis(v1) / 100]))
    assert all(len(v[1]) == 2 * n for v in out.values())
    return out


def _metrics(y, s, sev, nom, pert, thr10, thr5, tid, visit):
    det1 = pert & (visit == 1)
    return {"auroc": safe_auc(y, s), "sens_at_5fpr": sensitivity_at_fpr(y, s, 0.05),
            "far_at_10": float(np.mean(s[nom] > thr10)), "sens_at_10": float(np.mean(s[pert] > thr10)),
            "far_at_5": float(np.mean(s[nom] > thr5)), "sens_at_5": float(np.mean(s[pert] > thr5)),
            "sens_first_visit_at_10": float(np.mean(s[det1] > thr10)) if det1.any() else np.nan,
            "sens_lowest_severity_at_10": float(np.mean(s[pert & (sev == sev[pert].min())] > thr10)) if pert.any() else np.nan}


def paired_comparison(scores, comps, iters=1000, seed=2026, reference="BIS (proposed)"):
    """Per score: metrics on all follow-ups; paired patient-bootstrap CI of (reference - score)."""
    m = eval_mask(scores)
    ev = scores[m].reset_index(drop=True)
    y = ev.is_anomaly.to_numpy(int)
    sev, visit = ev.severity.to_numpy(float), ev.visit.to_numpy(int)
    nom, pert = y == 0, y == 1
    patients = ev.patient_id.astype(str).to_numpy()
    S = {k: v[0][m] for k, v in comps.items()}
    T = {k: (float(np.quantile(v[1], 0.90)), float(np.quantile(v[1], 0.95))) for k, v in comps.items()}
    point = {k: _metrics(y, S[k], sev, nom, pert, *T[k], None, visit) for k in S}
    keys = list(point[reference])
    uniq = np.unique(patients)
    rows_by_patient = {p: np.flatnonzero(patients == p) for p in uniq}
    rng = np.random.default_rng(seed)
    boot = {k: {mm: [] for mm in keys} for k in S if k != reference}
    for _ in range(iters):
        idx = np.concatenate([rows_by_patient[p] for p in rng.choice(uniq, len(uniq), replace=True)])
        yy, sv, vv = y[idx], sev[idx], visit[idx]
        if yy.min() == yy.max():
            continue
        ref = _metrics(yy, S[reference][idx], sv, yy == 0, yy == 1, *T[reference], None, vv)
        for k in boot:
            oth = _metrics(yy, S[k][idx], sv, yy == 0, yy == 1, *T[k], None, vv)
            for mm in keys:
                boot[k][mm].append(ref[mm] - oth[mm])
    rows = []
    for k, pm in point.items():
        r = {"score": k, "threshold_10": T[k][0], **pm}
        if k != reference:
            for mm in keys:
                b = np.asarray(boot[k][mm], float)
                b = b[np.isfinite(b)]
                r[f"diff_{mm}"] = point[reference][mm] - pm[mm]
                r[f"diff_{mm}_lo"], r[f"diff_{mm}_hi"] = (np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan))
        rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ R2: reliability of the alert calibration
def calibration_reliability(scores, val_bis, iters=1000, seed=2026, sizes=(10, 20, 50, 100, None)):
    """val_bis: nominal validation BIS, clean maps first, then their benign repeats (as saved by step 04)."""
    m = eval_mask(scores)
    ev = scores[m]
    nom = ev[ev.is_anomaly == 0]
    pert = ev[ev.is_anomaly == 1]
    n = len(val_bis) // 2
    sets = {"clean + repeat (published)": val_bis, "repeat only": val_bis[n:], "clean only": val_bis[:n]}
    comp_rows = []
    rng = np.random.default_rng(seed)
    pids = nom.patient_id.astype(str).to_numpy()
    up = np.unique(pids)
    rows_by_p = {p: np.flatnonzero(pids == p) for p in up}
    nb = nom.bis.to_numpy()
    for name, ref in sets.items():
        for target in (0.025, 0.05, 0.10):
            thr = float(np.quantile(ref, target))
            far = float(np.mean(nb < thr))
            bs = [np.mean(nb[np.concatenate([rows_by_p[p] for p in rng.choice(up, len(up))])] < thr) for _ in range(iters)]
            comp_rows.append({"calibration_set": name, "target": target, "threshold": thr, "observed_far": far,
                              "far_lo": float(np.percentile(bs, 2.5)), "far_hi": float(np.percentile(bs, 97.5)),
                              "sensitivity": float(np.mean(pert.bis < thr))})
    size_rows = []
    for name, ref in (("repeat only", val_bis[n:]), ("clean + repeat (published)", val_bis)):
        for size in sizes:
            k = n if size is None else min(size, n)
            fars = []
            for _ in range(iters):
                pick = rng.choice(n, k, replace=False)
                sub = ref[pick] if name == "repeat only" else np.concatenate([val_bis[:n][pick], val_bis[n:][pick]])
                fars.append(np.mean(nb < np.quantile(sub, 0.10)))
            fars = np.asarray(fars)
            size_rows.append({"calibration_set": name, "n_patients": k, "median_far": float(np.median(fars)),
                              "far_p05": float(np.percentile(fars, 5)), "far_p95": float(np.percentile(fars, 95)),
                              "p_far_above_015": float(np.mean(fars > 0.15))})
    return pd.DataFrame(comp_rows), pd.DataFrame(size_rows)


# ------------------------------------------------------------------ R3: early-warning evidence
def early_warning(scores, tau_w, iters=1000, seed=2026):
    """(a) per-family accounting of trajectories for the lead-time figure (alert = BIS < tau_w);
    (b) risk of a new prediction error at the next visit, given an alert at the current visit,
        among follow-up visits whose current prediction is correct."""
    corr = scores.corruption.astype(str)
    df = scores[~corr.str.startswith("progression")].copy()
    df["alert"] = (df.bis < tau_w).astype(int)
    df = df.sort_values(["trajectory_id", "visit"])
    acc, leads = [], []
    for tid, g in df.groupby("trajectory_id", sort=False):
        fu = g[g.visit > 0]
        a = fu.loc[fu.alert == 1, "visit"]
        e = fu.loc[fu.prediction_error == 1, "visit"]
        fam = "nominal" if g.corruption.iloc[0] == "nominal" else g.corruption.iloc[0]
        status = ("alert and error" if len(a) and len(e) else "error, no alert" if len(e) else
                  "alert, no error" if len(a) else "neither")
        acc.append({"trajectory_id": tid, "family": fam, "status": status, "baseline_error": int(g.prediction_error.iloc[0]),
                    "first_alert": a.min() if len(a) else np.nan, "first_error": e.min() if len(e) else np.nan})
    acc = pd.DataFrame(acc)
    acc["lead"] = acc.first_error - acc.first_alert
    counts = acc.groupby(["family", "status"]).size().unstack(fill_value=0).reset_index()
    # (b) next-visit risk
    df["next_error"] = df.groupby("trajectory_id").prediction_error.shift(-1)
    def _later(s):
        a = s.to_numpy(float)
        out = np.full(len(a), np.nan)
        for i in range(len(a) - 1):
            out[i] = a[i + 1:].max()
        return pd.Series(out, index=s.index)
    df["later_error"] = df.groupby("trajectory_id", group_keys=False, sort=False).prediction_error.apply(_later)
    at = df[(df.visit > 0) & df.next_error.notna() & (df.prediction_error == 0)]
    rows = []
    rng = np.random.default_rng(seed)
    for name, sub in (("perturbed trajectories", at[at.is_anomaly == 1]), ("nominal trajectories", at[at.corruption == "nominal"])):
        if sub.empty:
            continue
        for outcome in ("next_error", "later_error"):
            def rr(d):
                p1 = d.loc[d.alert == 1, outcome].mean(); p0 = d.loc[d.alert == 0, outcome].mean()
                return p1, p0, (p1 / p0 if p0 > 0 else np.nan), p1 - p0
            p1, p0, r, diff = rr(sub)
            pid = sub.patient_id.astype(str).to_numpy(); up = np.unique(pid)
            byp = {p: np.flatnonzero(pid == p) for p in up}
            bs = []
            for _ in range(iters):
                d = sub.iloc[np.concatenate([byp[p] for p in rng.choice(up, len(up))])]
                bs.append(rr(d))
            bs = np.asarray(bs, float)
            rows.append({"trajectories": name, "outcome": outcome, "n_visits": len(sub), "n_alert_visits": int(sub.alert.sum()),
                         "risk_after_alert": p1, "risk_without_alert": p0, "risk_ratio": r,
                         "rr_lo": float(np.nanpercentile(bs[:, 2], 2.5)), "rr_hi": float(np.nanpercentile(bs[:, 2], 97.5)),
                         "risk_difference": diff, "rd_lo": float(np.nanpercentile(bs[:, 3], 2.5)), "rd_hi": float(np.nanpercentile(bs[:, 3], 97.5))})
    return counts, acc, pd.DataFrame(rows)


# ------------------------------------------------------------------ R4: which component drove each alert
def alert_attribution(scores, tau_w, extreme=0.90):
    """Explanation of each alert (BIS < tau_w) by its components. Each risk is a percentile of nominal
    behaviour, so the components are compared on their own scale (not weighted): 'driver' is the
    component with the highest percentile, and a component is 'extreme' when it exceeds the 90th
    nominal percentile. The change risk is absent at first visits."""
    m = eval_mask(scores)
    ev = scores[m & (scores.bis < tau_w).to_numpy()].copy()
    cols = {"state_risk": "state", "delta_risk": "change", "quality_risk": "quality"}
    r = ev[list(cols)].astype(float)
    ev["driver"] = r.fillna(-1).idxmax(axis=1).map(cols)
    ev["family"] = np.where(ev.is_anomaly == 1, ev.corruption.astype(str), "nominal (false alert)")
    tab = ev.groupby("family").driver.value_counts(normalize=True).unstack(fill_value=0)
    for c in cols.values():
        if c not in tab:
            tab[c] = 0.0
    ext = pd.DataFrame({f"extreme_{v}": (r[k] > extreme).astype(float) for k, v in cols.items()}, index=ev.index)
    ext["family"] = ev.family
    tab = tab.join(ext.groupby("family").mean()).reset_index()
    tab["n_alerts"] = ev.groupby("family").size().reindex(tab.family).to_numpy()
    return tab


# ------------------------------------------------------------------ R5: progression with acquisition noise, parameter sensitivity
PROGRESSION_VARIANTS = {  # name: (kind, parameters)
    "diffuse 10%": ("diffuse", {"loss": 0.10}),
    "diffuse 20% (paper)": ("diffuse", {"loss": 0.20}),
    "diffuse 30%": ("diffuse", {"loss": 0.30}),
    "wedge 20deg 50%": ("wedge", {"width": 20, "depth": 0.50}),
    "wedge 40deg 30%": ("wedge", {"width": 40, "depth": 0.30}),
    "wedge 40deg 50% (paper)": ("wedge", {"width": 40, "depth": 0.50}),
    "wedge 40deg 70%": ("wedge", {"width": 40, "depth": 0.70}),
    "wedge 60deg 50%": ("wedge", {"width": 60, "depth": 0.50}),
}


def apply_progression(image_01, kind, params, severity, centre, stats):
    """Structural thinning in micrometres. 'diffuse': thickness x (1 - loss s). 'wedge': a sector of
    angular width `width` (flat core width-20 deg, Gaussian edges SD 10 deg, as in the paper for 40 deg)
    between 0.15 R and 0.95 R, thickness x (1 - depth s w), centred at angle `centre` (radians), which is
    drawn once per trajectory so that the defect deepens in place. Returns (map in [0, 1], mean loss in um)."""
    from .perturb import _polar
    lo, hi = float(stats["lower"]), float(stats["upper"])
    um = image_01.astype(np.float32) * (hi - lo) + lo
    s = float(severity)
    if kind == "diffuse":
        um = um * (1 - params["loss"] * s)
    else:
        h, w = um.shape
        ang, r = _polar(h, w)
        d = np.angle(np.exp(1j * (ang - centre)))
        half_core = np.deg2rad(max(params["width"] - 20, 0) / 2)
        weight = np.exp(-0.5 * (np.clip(np.abs(d) - half_core, 0, None) / np.deg2rad(10)) ** 2) * ((r >= 0.15) & (r <= 0.95))
        um = um * (1 - params["depth"] * s * weight)
    return np.clip((um - lo) / (hi - lo), 0, 1).astype(np.float32), float(np.mean(image_01 * (hi - lo) + lo) - np.mean(um))


def progression_summary(prog, nominal_fu, technical_fu, tau_w):
    """prog: scored progression follow-ups with columns variant, noise, severity, risk_score, bis, probability, loss_um."""
    rows = []
    for (var, noise), g in prog.groupby(["variant", "noise"], sort=False):
        tech = technical_fu[technical_fu.noise == noise] if "noise" in technical_fu else technical_fu
        yv = np.r_[np.zeros(len(nominal_fu)), np.ones(len(g))]
        yt = np.r_[np.zeros(len(g)), np.ones(len(tech))]
        rows.append({"variant": var, "noise": noise, "n_followups": len(g),
                     "mean_loss_um_at_s1": float(g.loc[g.severity == g.severity.max(), "loss_um"].mean()),
                     "alert_rate_watch": float(np.mean(g.bis < tau_w)),
                     "alert_rate_watch_s1": float(np.mean(g.loc[g.severity == g.severity.max(), "bis"] < tau_w)),
                     "auroc_vs_nominal": safe_auc(yv, np.r_[nominal_fu.risk_score, g.risk_score]),
                     "auroc_technical_vs_progression": safe_auc(yt, np.r_[g.risk_score, tech.risk_score]) if len(tech) else np.nan,
                     "spearman_prob_vs_severity": float(stats.spearmanr(g.severity, g.probability).statistic),
                     "mean_prob_change_s1": float(g.loc[g.severity == g.severity.max(), "probability"].mean() - g.baseline_probability.mean())})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ R6: site recalibration under larger repeat variability
def recalibrated_probe(probe, val_pairs_k, replace_reference: bool):
    """Copy of the probe whose thresholds (and optionally change-risk reference) are re-estimated from
    repeat pairs acquired at the site's variability. Thresholds = 10% / 2.5% quantiles of repeat BIS."""
    p = copy.deepcopy(probe)
    if replace_reference:
        uc, ur = p.project(val_pairs_k["clean_latents"]), p.project(val_pairs_k["repeat_latents"])
        p.reference = dict(p.reference, delta_l2=np.linalg.norm(ur - uc, axis=1), delta_cos=cosine_distance_rows(ur, uc))
    comp = p.component_risks(val_pairs_k["repeat_latents"], val_pairs_k["repeat_quality"], previous_latents=val_pairs_k["clean_latents"])
    rb = p.bis_from_components(comp)
    p.warning_threshold = float(np.quantile(rb, p.config.warning_nominal_fpr))
    p.critical_threshold = float(np.quantile(rb, p.config.critical_nominal_fpr))
    return p


def rescore_stress(p, scores, stress_lat, stress_quality=None):
    """BIS of saved stress acquisitions under a (recalibrated) probe. Quality risk is reused."""
    prev = previous_index(scores)
    has = prev >= 0
    pl = stress_lat.copy(); pl[has] = stress_lat[prev[has]]
    u, up = p.project(stress_lat), p.project(pl)
    d = 0.6 * empirical_percentile(np.linalg.norm(u - up, axis=1), p.reference["delta_l2"]) + \
        0.4 * empirical_percentile(cosine_distance_rows(u, up), p.reference["delta_cos"])
    d[~has] = np.nan
    comp = scores[["state_risk", "quality_risk"]].copy()
    comp["delta_risk"] = d
    return p.bis_from_components(comp)
