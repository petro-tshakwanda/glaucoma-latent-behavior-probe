"""ResNet-50 clinical reference model, two-stage training, calibration and metrics."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy import optimize, special
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, roc_auc_score, roc_curve)

LATENT_LAYER = "latent_state"


def build_resnet50_clinical_model(cfg):
    """Backbone (ResNet-50 by default; DenseNet-121 in Study 2) -> GAP latent z -> dropout -> 1 logit."""
    from tensorflow import keras
    from tensorflow.keras import layers
    import tensorflow as tf

    inputs = keras.Input(shape=(cfg.image_size, cfg.image_size, 3), name="oct_rnflt_input")
    constructors = {"resnet50": tf.keras.applications.ResNet50, "densenet121": tf.keras.applications.DenseNet121}
    name = getattr(cfg, "backbone", "resnet50")
    if name not in constructors:
        raise ValueError(f"Unsupported backbone {name!r}")
    backbone = constructors[name](include_top=False, weights="imagenet" if cfg.pretrained else None, input_tensor=inputs)
    latent = layers.GlobalAveragePooling2D(name=LATENT_LAYER)(backbone.output)
    x = layers.Dropout(cfg.dropout, name="head_dropout")(latent)
    logits = layers.Dense(1, activation=None, name="clinical_logit")(x)
    model = keras.Model(inputs, logits, name=f"{name}_clinical_model")
    backbone.trainable = False
    return model, backbone


def compile_clinical_model(model, learning_rate: float, cfg) -> None:
    from tensorflow import keras
    try:
        opt = keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=cfg.weight_decay)
    except Exception:  # pragma: no cover
        opt = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=opt,
        loss=keras.losses.BinaryCrossentropy(from_logits=True, label_smoothing=cfg.label_smoothing),
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.0),
                 keras.metrics.AUC(name="auc_roc", curve="ROC", from_logits=True),
                 keras.metrics.AUC(name="auc_pr", curve="PR", from_logits=True)],
    )


def configure_fine_tuning(backbone, unfreeze_last_n: int) -> None:
    from tensorflow.keras import layers
    backbone.trainable = True
    cutoff = max(0, len(backbone.layers) - unfreeze_last_n)
    for i, layer in enumerate(backbone.layers):
        layer.trainable = i >= cutoff
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False  # keep BN statistics frozen


def make_callbacks(stage: str, checkpoint_dir: Path, log_dir: Path, cfg) -> list:
    from tensorflow import keras
    return [
        keras.callbacks.ModelCheckpoint(str(Path(checkpoint_dir) / f"clinical_{stage}_best.keras"), monitor="val_auc_roc", mode="max", save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_auc_roc", mode="max", patience=cfg.early_stopping_patience, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", mode="min", factor=0.3, patience=max(2, cfg.early_stopping_patience // 2), min_lr=1e-7, verbose=1),
        keras.callbacks.CSVLogger(str(Path(log_dir) / f"training_{stage}.csv")),
        keras.callbacks.TerminateOnNaN(),
    ]


def class_weights(df: pd.DataFrame, target_col: str) -> dict[int, float]:
    counts = df[target_col].value_counts().sort_index()
    return {int(k): float(counts.sum() / (len(counts) * v)) for k, v in counts.items()}


# ------------------------------------------------------------------ calibration and metrics
def sigmoid(x) -> np.ndarray:
    return special.expit(np.asarray(x, dtype=np.float64))


def binary_entropy(prob: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(prob, dtype=float), 1e-8, 1 - 1e-8)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    logits = np.asarray(logits, float); labels = np.asarray(labels, float)

    def nll(log_t: float) -> float:
        p = np.clip(sigmoid(logits / np.exp(log_t)), 1e-8, 1 - 1e-8)
        return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))

    return float(np.exp(optimize.minimize_scalar(nll, bounds=(-4, 4), method="bounded").x))


def choose_threshold(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """Youden-J threshold on the validation set."""
    fpr, tpr, thr = roc_curve(labels, probabilities)
    ok = np.isfinite(thr)
    return float(thr[ok][np.argmax(tpr[ok] - fpr[ok])])


def threshold_for_sensitivity(labels: np.ndarray, probabilities: np.ndarray, target: float) -> float:
    """Highest threshold whose validation sensitivity is >= target (screening operating point)."""
    fpr, tpr, thr = roc_curve(labels, probabilities)
    ok = np.isfinite(thr) & (tpr >= target)
    return float(thr[ok].max()) if ok.any() else float(np.min(probabilities))


def fit_isotonic(probabilities: np.ndarray, labels: np.ndarray):
    from sklearn.isotonic import IsotonicRegression
    return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(probabilities, labels)


def expected_calibration_error(labels, probabilities, bins: int = 10) -> float:
    labels = np.asarray(labels); probabilities = np.asarray(probabilities)
    edges = np.linspace(0, 1, bins + 1)
    ids = np.clip(np.digitize(probabilities, edges) - 1, 0, bins - 1)
    return float(sum((ids == b).mean() * abs(labels[ids == b].mean() - probabilities[ids == b].mean()) for b in range(bins) if (ids == b).any()))


def binary_classification_metrics(labels, probabilities, threshold: float) -> dict[str, float]:
    labels = np.asarray(labels).astype(int); probabilities = np.asarray(probabilities, float)
    pred = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(labels, probabilities)), "pr_auc": float(average_precision_score(labels, probabilities)),
        "accuracy": float(accuracy_score(labels, pred)), "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "precision": float(precision_score(labels, pred, zero_division=0)), "sensitivity_recall": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)), "f1": float(f1_score(labels, pred, zero_division=0)),
        "brier": float(brier_score_loss(labels, probabilities)), "ece_10_bins": expected_calibration_error(labels, probabilities),
        "threshold": float(threshold), "n": int(len(labels)), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def clustered_bootstrap_ci(df: pd.DataFrame, metric_fn: Callable[[pd.DataFrame], float], cluster_col: str,
                           iterations: int, seed: int, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI resampling whole clusters (patients) with replacement."""
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby(cluster_col)}
    keys = np.array(list(groups))
    values = []
    for _ in range(iterations):
        sample = pd.concat([groups[k] for k in rng.choice(keys, size=len(keys), replace=True)], ignore_index=True)
        try:
            v = float(metric_fn(sample))
            if np.isfinite(v):
                values.append(v)
        except Exception:
            continue
    if not values:
        return (np.nan, np.nan)
    lo, hi = np.quantile(values, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def latent_and_logit_model(model):
    from tensorflow import keras
    return keras.Model(model.input, [model.get_layer(LATENT_LAYER).output, model.output])


def extract_latents(model, ds, df: pd.DataFrame, temperature: float) -> tuple[np.ndarray, pd.DataFrame]:
    joint = latent_and_logit_model(model)  # works for any backbone (layer name is fixed)
    lat, log, ids = [], [], []
    for images, _, sids in ds:
        z, logit = joint(images, training=False)
        lat.append(z.numpy()); log.append(np.asarray(logit).reshape(-1)); ids.extend([s.decode() for s in sids.numpy()])
    latents = np.concatenate(lat); logits = np.concatenate(log)
    meta = df.set_index("sample_id").loc[ids].reset_index().copy()
    meta["logit"] = logits
    meta["probability"] = sigmoid(logits / temperature)
    meta["uncertainty_entropy"] = binary_entropy(meta["probability"].to_numpy())
    return latents, meta
