"""Controlled pseudo-longitudinal trajectories.

Three trajectory categories are generated from held-out maps:
  * nominal     - visit 0 clean, visits 1..V-1 benign re-acquisitions (no anomaly)
  * technical   - acquisition/processing perturbations of increasing severity s = v/(V-1)
                  (behavioural stress tests; they do NOT simulate disease)
  * progression - simulated structural RNFL thinning (Study 2); used to test whether the
                  probe can tell true structural change from technical drift

The six ``original`` families and the random-number sequence they use are unchanged
from Study 1, so the reference run is reproduced exactly with the default config.
"""
from __future__ import annotations

from typing import Any, Mapping

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage

from .preprocess import load_rnflt_map, normalize_map_01, quality_features
from .probe import apply_nominal_repeat

ORIGINAL_FAMILIES = ["gaussian_noise", "blur", "intensity_drift", "rotation", "occlusion", "sector_dropout"]
OCT_FAMILIES = ["segmentation_failure", "motion_artifact", "signal_attenuation", "decentration", "vendor_shift", "shadow_artifact"]
PROGRESSION_KINDS = ["progression_diffuse", "progression_wedge"]
CORRUPTION_TYPES = ORIGINAL_FAMILIES  # backward-compatible name

CORRUPTION_SPEC = {
    "gaussian_noise": "additive N(0, sigma), sigma = 0.01 + 0.16 s",
    "blur": "Gaussian filter, sigma = 0.2 + 3.0 s pixels",
    "intensity_drift": "x * (1 - 0.55 s) + 0.20 s",
    "rotation": "rotation by +/-(2 + 18 s) degrees, reflect padding",
    "occlusion": "square patch of side (0.08 + 0.32 s) min(H, W) near centre, filled with median",
    "sector_dropout": "angular sector of width (15 + 90 s) degrees outside r > 0.15 min(H, W), filled with median",
    "segmentation_failure": "annular sector (20 + 70 s) deg wide, radial depth (0.15 + 0.30 s) R, collapsed to near-zero thickness",
    "motion_artifact": "1 + round(3 s) horizontal band displacements of +/-(2 + 12 s) px; blink band of round(2 + 8 s) rows set to 0 when s >= 0.4",
    "signal_attenuation": "x (1 - 0.30 s) (1 - 0.35 s r^2) + N(0, (0.01 + 0.05 s)^2)",
    "decentration": "translation by (0.03 + 0.12 s) W in a random direction, edge replication",
    "vendor_shift": "(1 + 0.15 s) x^(1 + 0.6 s) - 0.03 s, then down/up-sampling by factor 1 + 2 s",
    "shadow_artifact": "1 + round(5 s) radial shadows of width 2 + round(4 s) px attenuated to 35%",
    "progression_diffuse": "global RNFL thinning: thickness (um) x (1 - 0.20 s)",
    "progression_wedge": "wedge defect: 40 deg sector (Gaussian edges), 0.15-0.95 R, thickness (um) x (1 - 0.50 s w)",
}


def families_for(cfg) -> list[str]:
    return ORIGINAL_FAMILIES + (OCT_FAMILIES if getattr(cfg, "perturbation_set", "original") == "extended" else [])


def _polar(h: int, w: int):
    yy, xx = np.mgrid[:h, :w]
    cy, cx = h / 2.0, w / 2.0
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / (min(h, w) / 2.0)
    return np.arctan2(yy - cy, xx - cx), radius


def apply_corruption(image_01: np.ndarray, kind: str, severity: float, rng: np.random.Generator,
                     stats: Mapping[str, float] | None = None) -> np.ndarray:
    s = float(np.clip(severity, 0, 1))
    img = image_01.astype(np.float32).copy()
    h, w = img.shape
    # ---------------- Study 1 families (unchanged)
    if kind == "gaussian_noise":
        img = img + rng.normal(0.0, 0.01 + s * 0.16, size=img.shape).astype(np.float32)
    elif kind == "blur":
        img = ndimage.gaussian_filter(img, sigma=0.2 + s * 3.0)
    elif kind == "intensity_drift":
        img = img * (1.0 - 0.55 * s) + 0.20 * s
    elif kind == "rotation":
        img = ndimage.rotate(img, angle=(2.0 + 18.0 * s) * rng.choice([-1, 1]), reshape=False, order=1, mode="reflect")
    elif kind == "occlusion":
        side = int(min(h, w) * (0.08 + 0.32 * s))
        cy = h // 2 + int(rng.uniform(-0.1, 0.1) * h)
        cx = w // 2 + int(rng.uniform(-0.1, 0.1) * w)
        y0, y1 = np.clip([cy - side // 2, cy + side // 2], 0, h)
        x0, x1 = np.clip([cx - side // 2, cx + side // 2], 0, w)
        img[int(y0):int(y1), int(x0):int(x1)] = np.median(img)
    elif kind == "sector_dropout":
        yy, xx = np.mgrid[:h, :w]
        cy, cx = h / 2.0, w / 2.0
        ang = np.arctan2(yy - cy, xx - cx)
        start = rng.uniform(-np.pi, np.pi)
        width = np.deg2rad(15 + 90 * s)
        wrapped = np.angle(np.exp(1j * (ang - start)))
        mask = (np.abs(wrapped) < width / 2) & (np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) > 0.15 * min(h, w))
        img[mask] = np.median(img)
    # ---------------- Study 2 OCT-specific acquisition / processing failures
    elif kind == "segmentation_failure":
        ang, r = _polar(h, w)
        start = rng.uniform(-np.pi, np.pi)
        r0 = rng.uniform(0.2, 0.5)
        wrapped = np.angle(np.exp(1j * (ang - start)))
        mask = (np.abs(wrapped) < np.deg2rad(20 + 70 * s) / 2) & (r >= r0) & (r <= r0 + 0.15 + 0.30 * s)
        img[mask] = 0.01 + rng.uniform(0, 0.02, size=int(mask.sum())).astype(np.float32)
    elif kind == "motion_artifact":
        n_bands = 1 + int(round(3 * s))
        cuts = np.sort(rng.integers(int(0.1 * h), int(0.9 * h), size=n_bands))
        for c in cuts:
            off = int(round((2 + 12 * s) * rng.choice([-1, 1])))
            img[c:] = ndimage.shift(img[c:], shift=(0, off), order=0, mode="nearest")
        if s >= 0.4:
            bh = int(round(2 + 8 * s))
            b0 = int(rng.integers(0, h - bh))
            img[b0:b0 + bh] = 0.0
    elif kind == "signal_attenuation":
        _, r = _polar(h, w)
        img = img * (1 - 0.30 * s) * (1 - 0.35 * s * np.clip(r, 0, 1.5) ** 2)
        img = img + rng.normal(0.0, 0.01 + 0.05 * s, size=img.shape).astype(np.float32)
    elif kind == "decentration":
        theta = rng.uniform(-np.pi, np.pi)
        d = (0.03 + 0.12 * s) * w
        img = ndimage.shift(img, shift=(d * np.sin(theta), d * np.cos(theta)), order=1, mode="nearest")
    elif kind == "vendor_shift":
        img = (1 + 0.15 * s) * np.power(np.clip(img, 0, 1), 1 + 0.6 * s) - 0.03 * s
        f = 1 + 2 * s
        small = cv2.resize(img.astype(np.float32), (max(8, int(w / f)), max(8, int(h / f))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    elif kind == "shadow_artifact":
        ang, r = _polar(h, w)
        yy, xx = np.mgrid[:h, :w]
        cy, cx = h / 2.0, w / 2.0
        for _ in range(1 + int(round(5 * s))):
            t = rng.uniform(-np.pi, np.pi)
            # perpendicular distance (px) to the ray from the centre at angle t
            dist = np.abs(-(xx - cx) * np.sin(t) + (yy - cy) * np.cos(t))
            along = (xx - cx) * np.cos(t) + (yy - cy) * np.sin(t)
            mask = (dist <= (2 + round(4 * s)) / 2.0) & (along > 0)
            img[mask] *= 0.35
    # ---------------- Study 2 simulated structural progression (in micrometres)
    elif kind in PROGRESSION_KINDS:
        if stats is None:
            raise ValueError("progression kinds need intensity stats")
        lo, hi = float(stats["lower"]), float(stats["upper"])
        um = img * (hi - lo) + lo
        if kind == "progression_diffuse":
            um = um * (1 - 0.20 * s)
        else:
            ang, r = _polar(h, w)
            centre = rng.uniform(-np.pi, np.pi)
            d = np.angle(np.exp(1j * (ang - centre)))
            weight = np.exp(-0.5 * (np.clip(np.abs(d) - np.deg2rad(20), 0, None) / np.deg2rad(10)) ** 2)
            weight = weight * ((r >= 0.15) & (r <= 0.95))
            um = um * (1 - 0.50 * s * weight)
        img = (um - lo) / (hi - lo)
    else:
        raise ValueError(f"Unknown corruption: {kind}")
    return np.clip(img, 0.0, 1.0).astype(np.float32)


# --------------------------------------------------------------------------- trajectory generation
def _trajectory_kinds(cfg) -> list[tuple[str, str]]:
    """(kind, category) list per source map, in generation order."""
    n_nom = max(1, int(getattr(cfg, "nominal_trajectories_per_source", 1)))
    nominal = [("nominal" if n_nom == 1 else f"nominal_{k}", "nominal") for k in range(n_nom)]
    kinds = nominal + [(f, "technical") for f in families_for(cfg)]
    if getattr(cfg, "include_progression", False):
        kinds += [(p, "progression") for p in PROGRESSION_KINDS]
    return kinds


def _source_trajectories(row, clean: np.ndarray, kinds, cfg, rng, stats, target_col: str):
    V = cfg.trajectory_visits
    images, recs = [], []
    for kind, category in kinds:
        for v in range(V):
            if category == "nominal":
                img = clean if v == 0 else apply_nominal_repeat(clean, rng, getattr(cfg, "repeat_scale", 1.0))
                sev, anom = 0.0, 0
            else:
                sev = v / max(V - 1, 1)
                img = clean if v == 0 else apply_corruption(clean, kind, sev, rng, stats)
                anom = int(v > 0 and category == "technical")
            images.append(img)
            rec = {"trajectory_id": f"{row.sample_id}__{kind}", "sample_id": row.sample_id, "patient_id": row.patient_id,
                   "eye_id": row.eye_id, "visit": v, "time_gap": 1.0,
                   "corruption": "nominal" if category == "nominal" else kind, "category": category,
                   "severity": sev, "is_anomaly": anom, "clinical_label": int(row[target_col])}
            for extra in ("age", "male", "race", "hispanic"):
                if extra in row.index:
                    rec[extra] = row[extra]
            recs.append(rec)
    return images, recs


def build_stress_trajectories(test_df: pd.DataFrame, stats: Mapping[str, float], target_col: str, cfg) -> tuple[list[np.ndarray], pd.DataFrame]:
    """Materialise all trajectory images (Study 1 scale). Prefer ``generate_and_infer`` for large runs."""
    rng = np.random.default_rng(cfg.seed + 100)
    subset = test_df.sample(min(cfg.max_test_trajectories, len(test_df)), random_state=cfg.seed)
    if cfg.fast_dev_run:
        subset = subset.head(min(12, len(subset)))
    kinds = _trajectory_kinds(cfg)
    images, records = [], []
    for _, row in subset.iterrows():
        clean = normalize_map_01(load_rnflt_map(row.path), stats)
        im, rec = _source_trajectories(row, clean, kinds, cfg, rng, stats, target_col)
        images += im; records += rec
    return images, pd.DataFrame(records)


def generate_and_infer(source_df: pd.DataFrame, stats, target_col: str, model, cfg, seed_offset: int = 100,
                       max_sources: int | None = None) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Stream trajectories source by source (bounded memory). Returns metadata, latents, logits, quality."""
    from .probe import infer_images
    rng = np.random.default_rng(cfg.seed + seed_offset)
    n = len(source_df) if max_sources is None else min(max_sources, len(source_df))
    subset = source_df.sample(n, random_state=cfg.seed)
    if cfg.fast_dev_run:
        subset = subset.head(min(12, len(subset)))
    kinds = _trajectory_kinds(cfg)
    metas, lats, logs, quals = [], [], [], []
    for _, row in subset.iterrows():
        clean = normalize_map_01(load_rnflt_map(row.path), stats)
        images, recs = _source_trajectories(row, clean, kinds, cfg, rng, stats, target_col)
        z, logit = infer_images(model, images, cfg)
        metas += recs; lats.append(z.astype(np.float32)); logs.append(logit)
        quals.append(np.asarray([list(quality_features(im).values()) for im in images], float))
    return pd.DataFrame(metas), np.concatenate(lats), np.concatenate(logs), np.concatenate(quals)


def score_from_arrays(meta: pd.DataFrame, latents, logits, quality, probe, temperature: float, decision_threshold: float) -> pd.DataFrame:
    from .model import binary_entropy, sigmoid
    prob = sigmoid(logits / temperature)
    unc = binary_entropy(prob)
    res = meta.copy().reset_index(drop=True)
    prev_idx = np.full(len(res), -1, dtype=int)
    for _, g in res.groupby("trajectory_id", sort=False):
        idx = g.sort_values("visit").index.to_numpy()
        prev_idx[idx[1:]] = idx[:-1]
    has_prev = prev_idx >= 0
    prev = latents.copy()
    prev[has_prev] = latents[prev_idx[has_prev]]
    comp = probe.component_risks(latents, quality, previous_latents=prev, time_gap=res["time_gap"].to_numpy())
    comp.loc[~has_prev, "delta_risk"] = np.nan
    bis = probe.bis_from_components(comp)
    alerts = probe.alert_levels(bis, unc, res["trajectory_id"].astype(str).to_numpy())
    res = pd.concat([res, comp], axis=1)
    res["logit"] = logits; res["probability"] = prob; res["uncertainty_entropy"] = unc
    res["bis"] = bis; res["risk_score"] = 1.0 - bis / 100.0; res["alert_level"] = alerts
    res["prediction"] = (prob >= decision_threshold).astype(int)
    res["prediction_error"] = (res["prediction"] != res["clinical_label"]).astype(int)
    return res


def score_stress_trajectories(images, meta: pd.DataFrame, model, probe, temperature: float, decision_threshold: float, cfg):
    """Study 1 entry point (all images in memory). Returns (scores, latents)."""
    from .probe import infer_images
    latents, logits = infer_images(model, images, cfg)
    quality = np.asarray([list(quality_features(im).values()) for im in images], float)
    return score_from_arrays(meta, latents, logits, quality, probe, temperature, decision_threshold), latents
