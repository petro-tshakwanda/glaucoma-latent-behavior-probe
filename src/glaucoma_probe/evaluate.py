"""Evaluation of the behavioural probe.

Part A reproduces the analyses of the canonical notebook (Tables 4-6 of the
manuscript). Part B adds the additional analyses listed in the manuscript's
Section 2.9 (not run for the reported results) (per-family results, a deep k-NN baseline,
error anticipation, selective deferral, subgroup false-alert audit).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, roc_auc_score, roc_curve


# ------------------------------------------------------------------ generic
def safe_auc(labels, scores, metric: str = "roc") -> float:
    labels = np.asarray(labels).astype(int); scores = np.asarray(scores, float)
    ok = np.isfinite(scores)
    labels, scores = labels[ok], scores[ok]
    if np.unique(labels).size < 2:
        return np.nan
    return float(roc_auc_score(labels, scores) if metric == "roc" else average_precision_score(labels, scores))


def sensitivity_at_fpr(labels, scores, target_fpr: float = 0.05) -> float:
    labels = np.asarray(labels).astype(int); scores = np.asarray(scores, float)
    ok = np.isfinite(scores)
    fpr, tpr, _ = roc_curve(labels[ok], scores[ok])
    idx = np.where(fpr <= target_fpr)[0]
    return float(tpr[idx].max()) if idx.size else 0.0


def first_detection_delay(g: pd.DataFrame, threshold: float) -> float:
    an = g[g.is_anomaly == 1]
    if an.empty:
        return np.nan
    start = int(an.visit.min())
    hit = g[(g.visit >= start) & (g.risk_score >= threshold)]
    return np.inf if hit.empty else float(hit.visit.min() - start)


def prediction_flip_lead_time(g: pd.DataFrame, threshold: float) -> float:
    base = int(g.sort_values("visit").iloc[0]["prediction"])
    flipped = g[g.prediction != base]
    alerted = g[g.risk_score >= threshold]
    if flipped.empty or alerted.empty:
        return np.nan
    return float(flipped.visit.min() - alerted.visit.min())


# ------------------------------------------------------------------ Part A (canonical)
def probe_benchmark_table(scores: pd.DataFrame, warning_threshold: float) -> pd.DataFrame:
    ev = scores[scores.visit > 0].copy()
    defs = {"Proposed BIS risk": ev.risk_score, "State risk only": ev.state_risk, "Delta risk only": ev.delta_risk,
            "Prediction entropy": ev.uncertainty_entropy, "Mahalanobis distance": ev.mahalanobis}
    if "knn_distance" in ev:
        defs["Deep k-NN distance (k=10)"] = ev.knn_distance
    y = ev.is_anomaly.to_numpy()
    rows = [{"method": k, "roc_auc": safe_auc(y, v, "roc"), "pr_auc": safe_auc(y, v, "pr"),
             "pr_auc_chance": float(y.mean()), "sensitivity_at_5pct_fpr": sensitivity_at_fpr(y, v, 0.05),
             "spearman_severity": float(stats.spearmanr(ev.severity, v, nan_policy="omit").statistic)} for k, v in defs.items()]
    thr = 1.0 - warning_threshold / 100.0
    an = ev[ev.corruption != "nominal"]
    delays = an.groupby("trajectory_id", sort=False)[list(an.columns)].apply(first_detection_delay, threshold=thr)
    leads = an.groupby("trajectory_id", sort=False)[list(an.columns)].apply(prediction_flip_lead_time, threshold=thr)
    for r in rows:
        if r["method"] == "Proposed BIS risk":
            fin = delays[np.isfinite(delays)]
            r["median_detection_delay_visits"] = float(np.median(fin)) if len(fin) else np.nan
            r["detection_rate"] = float(np.isfinite(delays).mean())
            r["median_lead_time_to_prediction_flip"] = float(np.nanmedian(leads)) if leads.notna().any() else np.nan
    return pd.DataFrame(rows)


def bootstrap_auc_by_cluster(scores: pd.DataFrame, score_col: str, cluster_col: str, iterations: int, seed: int) -> tuple[float, float]:
    ev = scores[scores.visit > 0]
    groups = {k: g for k, g in ev.groupby(cluster_col)}
    keys = np.array(list(groups))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(iterations):
        s = pd.concat([groups[k] for k in rng.choice(keys, size=len(keys), replace=True)], ignore_index=True)
        a = safe_auc(s.is_anomaly, s[score_col])
        if np.isfinite(a):
            vals.append(a)
    return tuple(np.quantile(vals, [0.025, 0.975]).astype(float)) if vals else (np.nan, np.nan)


def ablation_table(scores: pd.DataFrame, cfg) -> pd.DataFrame:
    ev = scores[scores.visit > 0]
    comp = ev[["state_risk", "delta_risk", "quality_risk"]]
    schemes = {"state_only": {"state_risk": 1.0}, "state_plus_delta": {"state_risk": 0.72, "delta_risk": 0.28},
               "state_plus_quality": {"state_risk": 0.87, "quality_risk": 0.13},
               "full_bis": {"state_risk": cfg.bis_state_weight, "delta_risk": cfg.bis_delta_weight, "quality_risk": cfg.bis_quality_weight}}
    rows = []
    for name, w in schemes.items():
        m = comp[list(w)].to_numpy(float); v = np.array(list(w.values()))
        risk = np.nansum(m * v, axis=1) / np.clip(np.sum(np.isfinite(m) * v, axis=1), 1e-8, None)
        rows.append({"ablation": name, "roc_auc": safe_auc(ev.is_anomaly, risk), "pr_auc": safe_auc(ev.is_anomaly, risk, "pr"),
                     "sensitivity_at_5pct_fpr": sensitivity_at_fpr(ev.is_anomaly, risk)})
    return pd.DataFrame(rows)


def threshold_sensitivity(scores: pd.DataFrame, nominal_bis: np.ndarray) -> pd.DataFrame:
    ev = scores[scores.visit > 0]
    rows = []
    for t in (0.01, 0.025, 0.05, 0.10, 0.15):
        b = float(np.quantile(nominal_bis, t))
        tn, fp, fn, tp = confusion_matrix(ev.is_anomaly.astype(int), (ev.bis < b).astype(int), labels=[0, 1]).ravel()
        rows.append({"target_nominal_fpr": t, "bis_threshold": b, "observed_fpr": fp / max(fp + tn, 1),
                     "sensitivity": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1)})
    return pd.DataFrame(rows)


def clinical_robustness_by_severity(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (c, s), g in scores.groupby(["corruption", "severity"]):
        rows.append({"corruption": c, "severity": s,
                     "roc_auc": roc_auc_score(g.clinical_label, g.probability) if g.clinical_label.nunique() > 1 else np.nan,
                     "accuracy": accuracy_score(g.clinical_label, g.prediction), "mean_bis": g.bis.mean(), "error_rate": g.prediction_error.mean(), "n": len(g)})
    return pd.DataFrame(rows)


def bis_before_error(scores: pd.DataFrame) -> pd.DataFrame:
    recs = []
    for tid, g in scores.groupby("trajectory_id"):
        g = g.sort_values("visit")
        e = g.loc[g.prediction_error == 1, "visit"]
        a = g.loc[g.alert_level.isin(["watch", "alert"]), "visit"]
        recs.append({"trajectory_id": tid, "corruption": g.corruption.iloc[0],
                     "first_prediction_error_visit": float(e.min()) if not e.empty else np.nan,
                     "first_behavioral_alert_visit": float(a.min()) if not a.empty else np.nan})
    out = pd.DataFrame(recs)
    out["alert_lead_visits"] = out.first_prediction_error_visit - out.first_behavioral_alert_visit
    return out


# ------------------------------------------------------------------ Part B (extended, pre-specified)
def knn_distance(probe, train_latents: np.ndarray, query_latents: np.ndarray, k: int = 10) -> np.ndarray:
    """Deep k-NN OOD score (Sun et al., ICML 2022): distance to the k-th nearest
    L2-normalised training feature, computed in the probe's PCA space."""
    from sklearn.neighbors import NearestNeighbors
    def _n(x):
        return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)
    ref = _n(probe.project(train_latents)); q = _n(probe.project(query_latents))
    nn = NearestNeighbors(n_neighbors=k).fit(ref)
    return nn.kneighbors(q)[0][:, -1]


def per_family_table(scores: pd.DataFrame) -> pd.DataFrame:
    ev = scores[scores.visit > 0]
    nominal = ev[ev.corruption == "nominal"]
    rows = []
    cols = [c for c in ("risk_score", "state_risk", "delta_risk", "uncertainty_entropy", "knn_distance") if c in ev]
    for fam, g in ev[ev.corruption != "nominal"].groupby("corruption"):
        both = pd.concat([nominal, g])
        row = {"corruption": fam, "n_perturbed": len(g), "n_nominal": len(nominal),
               "clinical_error_rate": float(g.prediction_error.mean())}
        for c in cols:
            row[f"auroc_{c}"] = safe_auc(both.is_anomaly, both[c])
            row[f"sens5_{c}"] = sensitivity_at_fpr(both.is_anomaly, both[c])
        rows.append(row)
    return pd.DataFrame(rows)


def error_anticipation(scores: pd.DataFrame, warning_threshold: float) -> pd.DataFrame:
    """Does a low BIS identify visits where the frozen classifier is wrong?
    Evaluated on all follow-up visits (nominal and perturbed)."""
    ev = scores[scores.visit > 0]
    y = ev.prediction_error.to_numpy()
    rows = []
    for name, col in (("BIS risk", "risk_score"), ("Prediction entropy", "uncertainty_entropy"), ("State risk", "state_risk")):
        rows.append({"score": name, "auroc_for_error": safe_auc(y, ev[col]), "auprc_for_error": safe_auc(y, ev[col], "pr"), "error_prevalence": float(y.mean())})
    flagged = ev.bis < warning_threshold
    rows.append({"score": "watch-or-alert deferral", "error_rate_all": float(y.mean()),
                 "error_rate_retained": float(ev.loc[~flagged, "prediction_error"].mean()) if (~flagged).any() else np.nan,
                 "error_rate_deferred": float(ev.loc[flagged, "prediction_error"].mean()) if flagged.any() else np.nan,
                 "coverage": float((~flagged).mean())})
    return pd.DataFrame(rows)


def risk_coverage_curve(scores: pd.DataFrame, col: str = "risk_score", steps: int = 21) -> pd.DataFrame:
    ev = scores[scores.visit > 0].sort_values(col)
    n = len(ev); rows = []
    for cov in np.linspace(0.05, 1.0, steps):
        keep = ev.iloc[: max(1, int(round(cov * n)))]
        rows.append({"score": col, "coverage": cov, "selective_error_rate": float(keep.prediction_error.mean())})
    return pd.DataFrame(rows)


def subgroup_false_alert_audit(nominal: pd.DataFrame, warning_threshold: float) -> pd.DataFrame:
    """False-alert rate of the watch threshold on nominal test acquisitions,
    by sex, race and age tertile. Small subgroups are reported with n."""
    df = nominal.copy()
    df["false_alert"] = (df.bis < warning_threshold).astype(int)
    if "age" in df:
        df["age_group"] = pd.qcut(df["age"], 3, labels=["lower tertile", "middle tertile", "upper tertile"], duplicates="drop").astype(str)
    if "male" in df:
        df["sex"] = df["male"].map({1: "male", 0: "female"}).fillna("unknown")
    if "hispanic" in df:
        df["ethnicity"] = df["hispanic"].astype(str)
    rows = []
    for col in ("sex", "race", "ethnicity", "age_group"):
        if col not in df:
            continue
        for k, g in df.groupby(col):
            lo, hi = stats.beta.ppf([0.025, 0.975], g.false_alert.sum() + 0.5, len(g) - g.false_alert.sum() + 0.5)  # Jeffreys
            rows.append({"attribute": col, "group": k, "n": len(g), "false_alert_rate": float(g.false_alert.mean()), "ci95_low": float(lo), "ci95_high": float(hi)})
    return pd.DataFrame(rows)


def _add_groups(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "age" in df:
        df["age_group"] = pd.qcut(df["age"], 3, labels=["lower tertile", "middle tertile", "upper tertile"], duplicates="drop").astype(str)
    if "male" in df:
        df["sex"] = df["male"].map({1: "male", 0: "female"}).fillna("unknown")
    if "hispanic" in df:
        df["ethnicity"] = df["hispanic"].astype(str)
    return df


def subgroup_clinical_performance(pred: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Sensitivity, specificity and AUROC of the frozen classifier by subgroup (test set)."""
    df = _add_groups(pred)
    rows = []
    for col in ("sex", "race", "ethnicity", "age_group"):
        if col not in df:
            continue
        for k, g in df.groupby(col):
            y = g.label.to_numpy(int); p = g.probability.to_numpy(float); yhat = (p >= threshold).astype(int)
            pos, neg = (y == 1).sum(), (y == 0).sum()
            rows.append({"attribute": col, "group": k, "n": len(g), "n_glaucoma": int(pos),
                         "sensitivity": float(((yhat == 1) & (y == 1)).sum() / pos) if pos else np.nan,
                         "specificity": float(((yhat == 0) & (y == 0)).sum() / neg) if neg else np.nan,
                         "roc_auc": safe_auc(y, p)})
    return pd.DataFrame(rows)


def false_alert_disparity_test(nominal: pd.DataFrame, warning_threshold: float) -> pd.DataFrame:
    """Chi-square (or Fisher for 2x2 with small counts) test of equal false-alert rates across groups."""
    df = _add_groups(nominal)
    df["false_alert"] = (df.bis < warning_threshold).astype(int)
    rows = []
    for col in ("sex", "race", "ethnicity", "age_group"):
        if col not in df or df[col].nunique() < 2:
            continue
        table = pd.crosstab(df[col], df.false_alert).reindex(columns=[0, 1], fill_value=0)
        if table.shape == (2, 2) and table.values.min() < 5:
            p = float(stats.fisher_exact(table.values)[1]); test = "Fisher exact"
        else:
            p = float(stats.chi2_contingency(table.values)[1]) if table.values.sum(axis=0).min() > 0 else np.nan; test = "chi-square"
        rows.append({"attribute": col, "test": test, "p_value": p, "groups": int(table.shape[0])})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Study 2: progression vs technical drift
def progression_vs_drift(scores: pd.DataFrame, warning_threshold: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Can the probe separate technical drift from simulated structural thinning?
    Returns (per-severity summary, overall contrasts, per-progression-kind summary)."""
    ev = scores[(scores.visit > 0) & scores.category.isin(["technical", "progression", "nominal"])].copy()
    summ = (ev.groupby(["category", "severity"])
              .agg(mean_bis=("bis", "mean"), sem_bis=("bis", "sem"), false_or_true_alert_rate=("bis", lambda b: float((b < warning_threshold).mean())),
                   mean_prob_glaucoma=("probability", "mean"), mean_delta_risk=("delta_risk", "mean"), mean_state_risk=("state_risk", "mean"), n=("bis", "size"))
              .reset_index())
    prog = ev[ev.category == "progression"]; tech = ev[ev.category == "technical"]; nom = ev[ev.category == "nominal"]
    rows = []
    for name, col in (("BIS risk", "risk_score"), ("State risk", "state_risk"), ("Change risk", "delta_risk"), ("Quality risk", "quality_risk")):
        both = pd.concat([prog.assign(y=0), tech.assign(y=1)])
        rows.append({"score": name, "auroc_technical_vs_progression": safe_auc(both.y, both[col]),
                     "auroc_progression_vs_nominal": safe_auc(pd.concat([nom.assign(y=0), prog.assign(y=1)]).y,
                                                              pd.concat([nom.assign(y=0), prog.assign(y=1)])[col])})
    by_kind = prog.groupby("corruption").apply(lambda g: pd.Series({
        "alert_rate_at_watch": float((g.bis < warning_threshold).mean()),
        "spearman_prob_vs_severity": float(stats.spearmanr(g.severity, g.probability).statistic),
        "prediction_glaucoma_rate_at_s1": float(g.loc[g.severity == g.severity.max(), "prediction"].mean())}), include_groups=False).reset_index()
    return summ, pd.DataFrame(rows), by_kind


# ------------------------------------------------------------------ Study 2: weight tuning with leave-one-family-out
def _risk(comp: pd.DataFrame, w: tuple[float, float, float]) -> np.ndarray:
    m = comp[["state_risk", "delta_risk", "quality_risk"]].to_numpy(float); v = np.asarray(w, float)
    return np.nansum(m * v, axis=1) / np.clip(np.sum(np.isfinite(m) * v, axis=1), 1e-8, None)


def weight_grid(step: float = 0.05) -> list[tuple[float, float, float]]:
    n = int(round(1 / step)); out = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            out.append((i * step, j * step, round(1 - (i + j) * step, 10)))
    return [w for w in out if w[0] + w[1] > 0]


def weight_lofo(dev: pd.DataFrame, test: pd.DataFrame, default_w=(0.65, 0.25, 0.10), step: float = 0.05) -> pd.DataFrame:
    """For each technical family F: choose weights maximising sensitivity at 5% FPR on the
    DEVELOPMENT set (validation-map trajectories) without F; evaluate on TEST nominal + F."""
    dev = dev[(dev.visit > 0) & (dev.category != "progression")]
    test = test[(test.visit > 0) & (test.category != "progression")]
    grid = weight_grid(step); rows = []
    for fam in sorted(test.loc[test.category == "technical", "corruption"].unique()):
        d = dev[dev.corruption != fam]
        best = max(grid, key=lambda w: (sensitivity_at_fpr(d.is_anomaly, _risk(d, w), 0.05), safe_auc(d.is_anomaly, _risk(d, w))))
        t = test[(test.corruption == fam) | (test.category == "nominal")]
        rows.append({"held_out_family": fam, "w_state": best[0], "w_change": best[1], "w_quality": best[2],
                     "test_sens5_tuned": sensitivity_at_fpr(t.is_anomaly, _risk(t, best)), "test_sens5_default": sensitivity_at_fpr(t.is_anomaly, _risk(t, default_w)),
                     "test_auroc_tuned": safe_auc(t.is_anomaly, _risk(t, best)), "test_auroc_default": safe_auc(t.is_anomaly, _risk(t, default_w))})
    return pd.DataFrame(rows)


def balanced_summary(scores: pd.DataFrame) -> dict:
    """Prevalence-aware summary: chance AUPRC, AUPRC gain, false alerts per 100 nominal follow-ups."""
    ev = scores[(scores.visit > 0) & (scores.category != "progression")]
    y = ev.is_anomaly.to_numpy(); r = ev.risk_score.to_numpy()
    prev = float(y.mean()); ap = safe_auc(y, r, "pr")
    return {"n_followup": int(len(ev)), "n_perturbed": int(y.sum()), "n_nominal": int((1 - y).sum()), "prevalence": prev,
            "auprc": ap, "auprc_chance": prev, "auprc_gain": (ap - prev) / (1 - prev) if prev < 1 else np.nan}
