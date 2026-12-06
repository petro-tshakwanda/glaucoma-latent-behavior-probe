"""Behavioural Integrity Probe (BIS) on the frozen ResNet-50 latent state.

Notation (as in the manuscript):
  z_{i,t}  in R^2048 : GAP latent of eye i at visit t
  u_{i,t}            : PCA(Standardise(z_{i,t})), k = 48 components
  r^state            : 0.5 * F_M(Mahalanobis(u)) + 0.5 * F_I(IsolationForest(u))
  r^delta            : 0.6 * F_L2(||u_t - u_{t-1}|| / sqrt(dt)) + 0.4 * F_cos(1 - cos(u_t, u_{t-1}))
  r^quality          : F_Q(IsolationForest(quality descriptors))
  BIS                : 100 * [1 - sum_c w_c r^c / sum_{c available} w_c]
F_* are empirical CDFs of the reference (training, nominal) distribution.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import ndimage
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler, StandardScaler


def empirical_percentile(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    reference = np.sort(np.asarray(reference, float).reshape(-1))
    if reference.size == 0:
        raise ValueError("Empty reference distribution")
    return np.clip(np.searchsorted(reference, np.asarray(values, float), side="right") / reference.size, 0.0, 1.0)


def cosine_distance_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    sim = np.sum(a * b, axis=1) / np.clip(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-8, None)
    return 1.0 - np.clip(sim, -1.0, 1.0)


class BehavioralIntegrityProbe:
    """Unsupervised, post-hoc, non-intrusive latent-behaviour monitor."""

    def __init__(self, cfg):
        self.config = cfg
        self.scaler = StandardScaler()
        self.pca: PCA | None = None
        self.covariance = LedoitWolf()
        self.isolation = IsolationForest(n_estimators=cfg.isolation_estimators, contamination="auto", random_state=cfg.seed, n_jobs=-1)
        self.quality_scaler = RobustScaler()
        self.quality_isolation = IsolationForest(n_estimators=max(200, cfg.isolation_estimators // 2), contamination="auto", random_state=cfg.seed + 1, n_jobs=-1)
        self.reference: dict[str, np.ndarray] = {}
        self.warning_threshold: float | None = None
        self.critical_threshold: float | None = None
        self.uncertainty_escalation_threshold: float | None = None

    # -- projection
    def _project_fit(self, latents: np.ndarray) -> np.ndarray:
        x = self.scaler.fit_transform(latents)
        k = min(self.config.pca_components, x.shape[0] - 1, x.shape[1])
        self.pca = PCA(n_components=k, svd_solver="randomized", random_state=self.config.seed)
        return self.pca.fit_transform(x)

    def project(self, latents: np.ndarray) -> np.ndarray:
        if self.pca is None:
            raise RuntimeError("Probe not fitted")
        return self.pca.transform(self.scaler.transform(latents))

    def _state_raw(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = u - self.covariance.location_
        mahal = np.sqrt(np.clip(np.einsum("ij,jk,ik->i", c, self.covariance.precision_, c), 0, None))
        return mahal, -self.isolation.score_samples(u)

    # -- fitting on nominal training data only
    def fit(self, clean_latents, nominal_repeat_latents, clean_quality, nominal_repeat_quality) -> "BehavioralIntegrityProbe":
        u_clean = self._project_fit(clean_latents)
        u_rep = self.project(nominal_repeat_latents)
        self.covariance.fit(u_clean)
        self.isolation.fit(u_clean)
        mahal, iso = self._state_raw(u_clean)
        q = self.quality_scaler.fit_transform(np.vstack([clean_quality, nominal_repeat_quality]))
        self.quality_isolation.fit(q)
        self.reference = {
            "mahal": mahal, "isolation": iso,
            "delta_l2": np.linalg.norm(u_rep - u_clean, axis=1), "delta_cos": cosine_distance_rows(u_rep, u_clean),
            "quality": -self.quality_isolation.score_samples(q),
        }
        return self

    def component_risks(self, latents, quality, previous_latents=None, time_gap=None) -> pd.DataFrame:
        u = self.project(latents)
        mahal, iso = self._state_raw(u)
        state = 0.5 * empirical_percentile(mahal, self.reference["mahal"]) + 0.5 * empirical_percentile(iso, self.reference["isolation"])
        q_raw = -self.quality_isolation.score_samples(self.quality_scaler.transform(quality))
        quality_risk = empirical_percentile(q_raw, self.reference["quality"])
        delta = np.full(len(latents), np.nan)
        if previous_latents is not None:
            u_prev = self.project(previous_latents)
            gap = np.ones(len(latents)) if time_gap is None else np.clip(np.asarray(time_gap, float), 1e-6, None)
            d_l2 = np.linalg.norm(u - u_prev, axis=1) / np.sqrt(gap)
            d_cos = cosine_distance_rows(u, u_prev)
            delta = 0.6 * empirical_percentile(d_l2, self.reference["delta_l2"]) + 0.4 * empirical_percentile(d_cos, self.reference["delta_cos"])
        return pd.DataFrame({"state_risk": np.clip(state, 0, 1), "delta_risk": np.clip(delta, 0, 1), "quality_risk": np.clip(quality_risk, 0, 1),
                             "mahalanobis": mahal, "isolation_raw": iso})

    def bis_from_components(self, components: pd.DataFrame, weights: Mapping[str, float] | None = None) -> np.ndarray:
        weights = weights or {"state_risk": self.config.bis_state_weight, "delta_risk": self.config.bis_delta_weight, "quality_risk": self.config.bis_quality_weight}
        r = components[list(weights)].to_numpy(float)
        w = np.array([weights[k] for k in weights], float)
        avail = np.isfinite(r)
        agg = np.nansum(r * w[None, :], axis=1) / np.clip(np.sum(avail * w[None, :], axis=1), 1e-8, None)
        return 100.0 * (1.0 - np.clip(agg, 0, 1))

    # -- alerting
    def calibrate_alerts(self, nominal_bis: np.ndarray, nominal_uncertainty: np.ndarray) -> None:
        self.warning_threshold = float(np.quantile(nominal_bis, self.config.warning_nominal_fpr))
        self.critical_threshold = float(np.quantile(nominal_bis, self.config.critical_nominal_fpr))
        self.uncertainty_escalation_threshold = float(np.quantile(nominal_uncertainty, self.config.uncertainty_escalation_quantile))

    def alert_levels(self, bis: np.ndarray, uncertainty: np.ndarray, trajectory_ids: Sequence[str]) -> np.ndarray:
        """normal / watch / alert with uncertainty and 2-of-3 persistence escalation."""
        if self.warning_threshold is None:
            raise RuntimeError("Alerts not calibrated")
        frame = pd.DataFrame({"tid": trajectory_ids, "bis": bis, "unc": uncertainty})
        levels = np.full(len(frame), "normal", dtype=object)
        below_w = frame.bis.to_numpy() < self.warning_threshold
        levels[below_w] = "watch"
        critical = frame.bis.to_numpy() < self.critical_threshold
        levels[critical | (below_w & (frame.unc.to_numpy() >= self.uncertainty_escalation_threshold))] = "alert"
        for _, g in frame.groupby("tid", sort=False):
            idx = g.index.to_numpy()
            for pos, gi in enumerate(idx):
                window = idx[max(0, pos - 2): pos + 1]
                if np.sum(np.isin(levels[window], ["watch", "alert"])) >= 2:
                    levels[gi] = "alert"
        return levels


# ------------------------------------------------------------------ nominal repeat acquisitions
def apply_nominal_repeat(image_01: np.ndarray, rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    """Benign re-acquisition. At scale k: contrast x U(1-0.02k, 1+0.02k), brightness + U(-0.01k, 0.01k),
    Gaussian noise sigma = 0.006k, integer shift in [-r, r] pixels with r = max(1, round(k)).
    scale = 1 reproduces the Study 1 reference exactly (same random-number sequence)."""
    image = image_01.astype(np.float32).copy()
    k = float(scale)
    r = max(1, int(round(k)))
    contrast = rng.uniform(1 - 0.02 * k, 1 + 0.02 * k)
    brightness = rng.uniform(-0.01 * k, 0.01 * k)
    noise = rng.normal(0.0, 0.006 * k, size=image.shape).astype(np.float32)
    sx, sy = rng.integers(-r, r + 1, size=2)
    image = ndimage.shift(image, shift=(sy, sx), order=1, mode="reflect")
    return np.clip(image * contrast + brightness + noise, 0.0, 1.0)


_JOINT_CACHE: dict = {}


def infer_images(model, images_01: Sequence[np.ndarray], cfg, batch_size: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Latent z and logit for [0,1] maps, through the frozen model (inference mode)."""
    from .model import latent_and_logit_model
    from .preprocess import backbone_preprocess, to_model_input
    key = id(model)
    if key not in _JOINT_CACHE:
        _JOINT_CACHE.clear()
        _JOINT_CACHE[key] = latent_and_logit_model(model)
    joint = _JOINT_CACHE[key]
    prep = backbone_preprocess(getattr(cfg, "backbone", "resnet50"))
    bs = batch_size or max(cfg.batch_size, 64)
    lat, log = [], []
    for s in range(0, len(images_01), bs):
        batch = prep(np.stack([to_model_input(im, cfg.image_size) for im in images_01[s: s + bs]]))
        z, logit = joint(batch, training=False)
        lat.append(np.asarray(z)); log.append(np.asarray(logit).reshape(-1))
    return np.concatenate(lat), np.concatenate(log)


def create_nominal_pairs(df: pd.DataFrame, stats, model, cfg) -> dict[str, np.ndarray]:
    from .preprocess import load_rnflt_map, normalize_map_01, quality_features
    rng = np.random.default_rng(cfg.seed)
    subset = df.head(64) if cfg.fast_dev_run else df
    clean, rep, qc, qr = [], [], [], []
    for p in subset["path"]:
        c = normalize_map_01(load_rnflt_map(p), stats)
        r = apply_nominal_repeat(c, rng, getattr(cfg, "repeat_scale", 1.0))
        clean.append(c); rep.append(r)
        qc.append(list(quality_features(c).values())); qr.append(list(quality_features(r).values()))
    zc, lc = infer_images(model, clean, cfg)
    zr, lr = infer_images(model, rep, cfg)
    return {"sample_ids": subset["sample_id"].astype(str).to_numpy(), "clean_latents": zc, "repeat_latents": zr,
            "clean_logits": lc, "repeat_logits": lr, "clean_quality": np.asarray(qc, float), "repeat_quality": np.asarray(qr, float)}
