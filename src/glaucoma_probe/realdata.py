"""Study 3: real-data evaluation of a frozen model + probe (any site, any device).

Manifest (CSV) columns
  required : patient_id, eye_id, visit_time, image_path
  optional : session_id      repeat scans of one eye in one session share a session_id (recalibration)
             device          scanner model/serial; a change within an eye marks a device-change visit
             site            acquisition site
             glaucoma        0/1 reference diagnosis (external clinical validation)
             progression     0/1 confirmed progression of the eye (clinician / event-based)
             quality_flag    0/1 technically poor scan as judged by the device or a grader
             signal_strength device signal-strength index (lower = worse)
Images: .npz (key 'rnflt' or the first 2-D array), .npy, or an image file (.png/.tif/.jpg) whose
pixel values are converted to micrometres with --um-scale/--um-offset. Maps are resized to the
225 x 225 grid of the training data. Patient identifiers must be pseudonymised before use.
"""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import cv2
import numpy as np
import pandas as pd

from .evaluate import safe_auc
from .model import binary_classification_metrics, binary_entropy, sigmoid
from .preprocess import normalize_map_01, quality_features
from .probe import infer_images

MAP_SIZE = 225


# --------------------------------------------------------------------------- loading
def load_real_map(path: str | Path, um_scale: float = 1.0, um_offset: float = 0.0, flip_lr: bool = False) -> np.ndarray:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".npz":
        with np.load(path, allow_pickle=True) as d:
            key = "rnflt" if "rnflt" in d.files else next(k for k in d.files if np.asarray(d[k]).ndim == 2)
            arr = np.asarray(d[key], dtype=np.float32)
    elif suffix == ".npy":
        arr = np.load(path).astype(np.float32)
    else:
        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise FileNotFoundError(path)
        if arr.ndim == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        arr = arr.astype(np.float32) * um_scale + um_offset
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError(f"{path.name}: expected a 2-D thickness map, got {arr.shape}")
    if arr.shape != (MAP_SIZE, MAP_SIZE):
        arr = cv2.resize(arr, (MAP_SIZE, MAP_SIZE), interpolation=cv2.INTER_AREA)
    return np.fliplr(arr) if flip_lr else arr


def read_manifest(csv_path: str | Path, base_dir: str | Path | None = None) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"patient_id", "eye_id", "visit_time", "image_path"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    base = Path(base_dir) if base_dir else Path(csv_path).parent
    df["image_path"] = [str(p if Path(p).is_absolute() else base / p) for p in df.image_path]
    parsed = pd.to_datetime(df["visit_time"], errors="coerce")
    df["visit_order"] = parsed if parsed.notna().mean() >= 0.95 else pd.to_numeric(df["visit_time"], errors="coerce")
    if df.visit_order.isna().any():
        raise ValueError("visit_time must be a date or a number for every row")
    sort_cols = ["eye_id", "visit_order"] + (["session_id"] if "session_id" in df else [])
    return df.sort_values(sort_cols, kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------- scoring
def score_rows(df: pd.DataFrame, model, probe, stats: Mapping[str, float], cal: Mapping[str, float], cfg,
               prev_index: np.ndarray, um_scale=1.0, um_offset=0.0, flip_lr=False,
               warning=None, critical=None) -> pd.DataFrame:
    """Infer latents/logits for every row; prev_index[i] = row index of the comparison scan (-1: none)."""
    maps = [normalize_map_01(load_real_map(p, um_scale, um_offset, flip_lr), stats) for p in df.image_path]
    lat, logit = [], []
    for s in range(0, len(maps), 256):
        z, lg = infer_images(model, maps[s:s + 256], cfg)
        lat.append(z); logit.append(lg)
    latents, logits = np.concatenate(lat), np.concatenate(logit)
    quality = np.asarray([list(quality_features(m).values()) for m in maps], float)
    has_prev = prev_index >= 0
    prev = latents.copy(); prev[has_prev] = latents[prev_index[has_prev]]
    comp = probe.component_risks(latents, quality, previous_latents=prev, time_gap=np.ones(len(df)))
    comp.loc[~has_prev, "delta_risk"] = np.nan
    out = pd.concat([df.reset_index(drop=True), comp], axis=1)
    out["bis"] = probe.bis_from_components(comp)
    out["risk_score"] = 1 - out.bis / 100
    out["probability"] = sigmoid(logits / cal["temperature"])
    out["uncertainty_entropy"] = binary_entropy(out.probability.to_numpy())
    out["prediction"] = (out.probability >= cal["decision_threshold"]).astype(int)
    w = probe.warning_threshold if warning is None else warning
    c = probe.critical_threshold if critical is None else critical
    out["alert_level"] = np.where(out.bis < c, "alert", np.where(out.bis < w, "watch", "normal"))
    return out, latents


def previous_in_eye(df: pd.DataFrame) -> np.ndarray:
    prev = np.full(len(df), -1)
    for _, g in df.groupby("eye_id", sort=False):
        idx = g.index.to_numpy()
        prev[idx[1:]] = idx[:-1]
    return prev


def first_in_session(df: pd.DataFrame) -> np.ndarray:
    """For repeat scans: compare every scan of a session with the session's first scan."""
    key = df["session_id"] if "session_id" in df else df["eye_id"].astype(str) + "|" + df["visit_time"].astype(str)
    prev = np.full(len(df), -1)
    for _, g in df.groupby(key, sort=False):
        idx = g.index.to_numpy()
        prev[idx[1:]] = idx[0]
    return prev


# --------------------------------------------------------------------------- recalibration
def recalibrate(scored_repeats: pd.DataFrame, probe, latents: np.ndarray, prev_index: np.ndarray,
                warning_fpr: float, critical_fpr: float, seed: int = 2026) -> tuple[dict, pd.DataFrame]:
    """Site thresholds from real repeat scans. Two-fold patient-level cross-fitting estimates the
    false-alert rate that site thresholds achieve on unseen patients; the final thresholds use all
    patients. Also returns site change-risk references (real repeat displacements)."""
    rep = scored_repeats.assign(prev=prev_index)
    rep = rep[rep.prev >= 0]
    if rep.patient_id.nunique() < 10:
        raise ValueError("Need repeat scans from at least 10 patients for recalibration")
    rng = np.random.default_rng(seed)
    pts = np.array(sorted(rep.patient_id.astype(str).unique()), dtype=object); rng.shuffle(pts)
    folds = [set(pts[: len(pts) // 2]), set(pts[len(pts) // 2:])]
    rep = rep.assign(patient_id=rep.patient_id.astype(str))
    rows = []
    for k in (0, 1):
        fit, ev = rep[rep.patient_id.isin(folds[k])], rep[~rep.patient_id.isin(folds[k])]
        w, c = np.quantile(fit.bis, warning_fpr), np.quantile(fit.bis, critical_fpr)
        rows.append({"fold": k, "n_eval": len(ev),
                     "far_watch_study_thresholds": float((ev.bis < probe.warning_threshold).mean()),
                     "far_watch_site_thresholds": float((ev.bis < w).mean()),
                     "far_critical_study_thresholds": float((ev.bis < probe.critical_threshold).mean()),
                     "far_critical_site_thresholds": float((ev.bis < c).mean())})
    u = probe.project(latents)
    i, j = rep.index.to_numpy(), rep.prev.to_numpy()
    d_l2 = np.linalg.norm(u[i] - u[j], axis=1)
    d_cos = 1 - np.sum(u[i] * u[j], axis=1) / np.clip(np.linalg.norm(u[i], axis=1) * np.linalg.norm(u[j], axis=1), 1e-8, None)
    site = {"warning_threshold": float(np.quantile(rep.bis, warning_fpr)), "critical_threshold": float(np.quantile(rep.bis, critical_fpr)),
            "study_warning_threshold": float(probe.warning_threshold), "study_critical_threshold": float(probe.critical_threshold),
            "n_repeat_pairs": int(len(rep)), "n_patients": int(rep.patient_id.nunique()),
            "delta_l2_reference": d_l2.tolist(), "delta_cos_reference": d_cos.tolist()}
    return site, pd.DataFrame(rows)


def site_adapted_probe(probe, site: Mapping):
    """Copy of the probe whose change-risk reference uses real site repeat displacements."""
    import copy
    p = copy.deepcopy(probe)
    p.reference["delta_l2"] = np.asarray(site["delta_l2_reference"], float)
    p.reference["delta_cos"] = np.asarray(site["delta_cos_reference"], float)
    return p


# --------------------------------------------------------------------------- longitudinal / external evaluation
def evaluate_longitudinal(sc: pd.DataFrame, reference_bis: np.ndarray, decision_threshold: float,
                          bootstrap: int = 1000, seed: int = 2026) -> dict:
    from .model import clustered_bootstrap_ci
    res: dict = {"n_scans": int(len(sc)), "n_eyes": int(sc.eye_id.nunique()), "n_patients": int(sc.patient_id.nunique())}
    visits = sc.groupby("eye_id").size()
    res["eyes_with_3plus_visits"] = int((visits >= 3).sum())
    alerted = sc.alert_level != "normal"
    res["alert_rate_all_scans"] = float(alerted.mean())
    first = sc.groupby("eye_id").head(1)
    # external shift: first-visit BIS against the developer's nominal validation BIS
    y = np.r_[np.zeros(len(reference_bis)), np.ones(len(first))]
    res["auroc_external_vs_development_bis"] = safe_auc(y, np.r_[1 - reference_bis / 100, first.risk_score])
    res["median_bis_first_visit"] = float(first.bis.median())
    if "glaucoma" in sc and sc.glaucoma.notna().any():
        g = first.dropna(subset=["glaucoma"])
        m = binary_classification_metrics(g.glaucoma.astype(int), g.probability, decision_threshold)
        ev = g.assign(label=g.glaucoma.astype(int))
        lo, hi = clustered_bootstrap_ci(ev, lambda f: binary_classification_metrics(f.label, f.probability, decision_threshold)["roc_auc"],
                                        "patient_id", bootstrap, seed)
        res["external_clinical"] = {**{k: m[k] for k in ("roc_auc", "sensitivity_recall", "specificity", "balanced_accuracy", "ece_10_bins", "n")},
                                    "roc_auc_ci95": [lo, hi]}
    follow = sc[sc.delta_risk.notna()].copy()
    if "device" in sc:
        prev_dev = sc.groupby("eye_id")["device"].shift(1)
        sc_change = (sc.device != prev_dev) & prev_dev.notna()
        follow["device_change"] = sc_change[follow.index].astype(int)
        if follow.device_change.nunique() == 2:
            res["device_change"] = {"n_change_visits": int(follow.device_change.sum()),
                                    "auroc_bis_risk": safe_auc(follow.device_change, follow.risk_score),
                                    "auroc_change_risk": safe_auc(follow.device_change, follow.delta_risk),
                                    "alert_rate_change_visits": float((follow[follow.device_change == 1].alert_level != "normal").mean()),
                                    "alert_rate_same_device_visits": float((follow[follow.device_change == 0].alert_level != "normal").mean())}
    for col in ("quality_flag",):
        if col in sc and sc[col].nunique() == 2:
            res["poor_quality"] = {"n_flagged": int(sc[col].sum()), "auroc_bis_risk": safe_auc(sc[col], sc.risk_score),
                                   "alert_rate_flagged": float((sc[sc[col] == 1].alert_level != "normal").mean()),
                                   "alert_rate_unflagged": float((sc[sc[col] == 0].alert_level != "normal").mean())}
    if "signal_strength" in sc and sc.signal_strength.notna().sum() > 10:
        res["spearman_bis_vs_signal_strength"] = float(sc[["bis", "signal_strength"]].corr("spearman").iloc[0, 1])
    if "progression" in sc and sc.progression.nunique() == 2:
        eye = sc.groupby("eye_id").agg(progression=("progression", "max"), any_alert=("alert_level", lambda a: (a != "normal").any()),
                                       max_change=("delta_risk", "max"), prob_slope=("probability", lambda p: np.polyfit(np.arange(len(p)), p, 1)[0] if len(p) > 1 else np.nan))
        res["progression"] = {"n_progressing_eyes": int(eye.progression.sum()), "n_stable_eyes": int((eye.progression == 0).sum()),
                              "eye_alert_rate_progressing": float(eye[eye.progression == 1].any_alert.mean()),
                              "eye_alert_rate_stable": float(eye[eye.progression == 0].any_alert.mean()),
                              "auroc_max_change_risk_progressing_vs_stable": safe_auc(eye.progression, eye.max_change),
                              "auroc_probability_slope_progressing_vs_stable": safe_auc(eye.progression, eye.prob_slope)}
    return res


# --------------------------------------------------------------------------- shadow deployment
REVIEW_COLUMNS = ["technical_problem (yes/no)", "problem_type", "clinically_relevant_change (yes/no)",
                  "would_rely_on_ai_output (yes/no)", "reviewer_id", "review_date", "comments"]


def make_review_queue(sc: pd.DataFrame, n_normal_per_alert: float = 1.0, seed: int = 2026) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Blinded review queue: every watch/alert scan plus a random sample of normal scans, shuffled.
    Returns (queue for reviewers, key kept by the study team with sampling weights)."""
    rng = np.random.default_rng(seed)
    flagged = sc[sc.alert_level != "normal"]
    normal = sc[sc.alert_level == "normal"]
    k = min(len(normal), int(np.ceil(n_normal_per_alert * max(len(flagged), 1))))
    sampled = normal.iloc[rng.choice(len(normal), size=k, replace=False)] if k else normal.iloc[:0]
    key = pd.concat([flagged.assign(sampling_weight=1.0),
                     sampled.assign(sampling_weight=len(normal) / max(k, 1))])
    key = key.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    key.insert(0, "review_id", [f"R{i:05d}" for i in range(1, len(key) + 1)])
    queue = key[["review_id", "patient_id", "eye_id", "visit_time", "image_path"]].copy()
    for c in REVIEW_COLUMNS:
        queue[c] = ""
    keep = ["review_id", "patient_id", "eye_id", "visit_time", "alert_level", "bis", "state_risk", "delta_risk", "quality_risk",
            "probability", "sampling_weight"]
    return queue, key[[c for c in keep if c in key]]


def analyse_reviews(reviews: pd.DataFrame, key: pd.DataFrame) -> dict:
    """PPV/NPV of alerts for a reviewer-confirmed technical problem, weighted sensitivity, and
    Cohen's kappa when two reviewers rated the same scans."""
    col = "technical_problem (yes/no)"
    r = reviews.copy()
    r["problem"] = r[col].astype(str).str.strip().str.lower().map({"yes": 1, "y": 1, "1": 1, "no": 0, "n": 0, "0": 0})
    r = r.dropna(subset=["problem"])
    out: dict = {"n_reviews": int(len(r)), "n_scans_reviewed": int(r.review_id.nunique())}
    if r.groupby("review_id").reviewer_id.nunique().max() >= 2:
        from sklearn.metrics import cohen_kappa_score
        two = r.sort_values("reviewer_id").groupby("review_id").filter(lambda g: len(g) >= 2).groupby("review_id").problem.apply(list)
        out["cohen_kappa"] = float(cohen_kappa_score([v[0] for v in two], [v[1] for v in two]))
    cons = r.groupby("review_id").problem.agg(lambda p: int(np.mean(p) >= 0.5)).rename("problem").reset_index()
    m = key.merge(cons, on="review_id")
    m["alerted"] = (m.alert_level != "normal").astype(int)
    a, n = m[m.alerted == 1], m[m.alerted == 0]
    out["ppv_alert_for_technical_problem"] = float(a.problem.mean()) if len(a) else np.nan
    out["npv_normal_for_no_problem"] = float(1 - n.problem.mean()) if len(n) else np.nan
    tp = (a.problem * a.sampling_weight).sum(); fn = (n.problem * n.sampling_weight).sum()
    out["weighted_sensitivity_for_technical_problem"] = float(tp / (tp + fn)) if (tp + fn) > 0 else np.nan
    if "clinically_relevant_change (yes/no)" in reviews:
        out["note"] = "clinically_relevant_change answers are summarised descriptively in review_details.csv"
    return out
