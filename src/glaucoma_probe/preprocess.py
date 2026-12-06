"""RNFLT-map loading, normalisation, image-quality descriptors and tf.data pipeline."""
from __future__ import annotations

from pathlib import Path
from typing import Mapping

import cv2
import numpy as np
import pandas as pd

QUALITY_FEATURES = ("finite_fraction", "dynamic_range", "zero_fraction", "sharpness")


def load_rnflt_map(path: str | Path) -> np.ndarray:
    with np.load(Path(path), allow_pickle=True) as data:
        if "rnflt" not in data.files:
            raise KeyError(f"{Path(path).name} has no 'rnflt' array")
        image = np.asarray(data["rnflt"], dtype=np.float32).squeeze()
    if image.ndim != 2:
        raise ValueError(f"Expected 2-D RNFLT map, got {image.shape}")
    return image


def compute_training_intensity_stats(index_df: pd.DataFrame, lower_q: float = 0.005, upper_q: float = 0.995,
                                     max_files: int | None = None) -> dict[str, float]:
    """Robust intensity range from the training split only (no test leakage)."""
    paths = index_df.loc[index_df["split"] == "train", "path"].tolist()
    if max_files is not None:
        paths = paths[:max_files]
    values = []
    for p in paths:
        img = load_rnflt_map(p)
        finite = img[np.isfinite(img)]
        if finite.size:
            values.append(finite.reshape(-1))
    merged = np.concatenate(values)
    stats = {
        "lower": float(np.quantile(merged, lower_q)), "upper": float(np.quantile(merged, upper_q)),
        "median": float(np.median(merged)), "mean": float(np.mean(merged)), "std": float(np.std(merged)),
    }
    if stats["upper"] <= stats["lower"]:
        raise ValueError("Invalid training intensity range")
    return stats


def normalize_map_01(image: np.ndarray, stats: Mapping[str, float]) -> np.ndarray:
    lower, upper, median = float(stats["lower"]), float(stats["upper"]), float(stats["median"])
    image = np.nan_to_num(image.astype(np.float32), nan=median, posinf=upper, neginf=lower)
    image = np.clip(image, lower, upper)
    return np.clip((image - lower) / max(upper - lower, 1e-8), 0.0, 1.0)


def quality_features(image_01: np.ndarray) -> dict[str, float]:
    finite_fraction = float(np.isfinite(image_01).mean())
    clean = np.nan_to_num(image_01.astype(np.float32), nan=0.0)
    p05, p95 = np.quantile(clean, [0.05, 0.95])
    return {
        "finite_fraction": finite_fraction,
        "dynamic_range": float(p95 - p05),
        "zero_fraction": float((clean <= 1e-6).mean()),
        "sharpness": float(cv2.Laplacian((clean * 255).astype(np.uint8), cv2.CV_64F).var()),
    }


def backbone_preprocess(backbone: str):
    """ImageNet preprocessing function matching the backbone's pretrained weights."""
    import tensorflow as tf
    apps = tf.keras.applications
    table = {"resnet50": apps.resnet50.preprocess_input, "densenet121": apps.densenet.preprocess_input}
    if backbone not in table:
        raise ValueError(f"Unsupported backbone {backbone!r}; choose from {sorted(table)}")
    return table[backbone]


def to_model_input(image_01: np.ndarray, image_size: int) -> np.ndarray:
    """[0,1] map -> resized 3-channel 0-255 array (before backbone preprocessing)."""
    resized = cv2.resize(image_01.astype(np.float32), (image_size, image_size), interpolation=cv2.INTER_AREA)
    return (np.repeat(resized[..., None], 3, axis=-1) * 255.0).astype(np.float32)


def preprocess_for_resnet(image_01: np.ndarray, image_size: int, backbone: str = "resnet50") -> np.ndarray:
    return np.asarray(backbone_preprocess(backbone)(to_model_input(image_01, image_size)))


def make_tf_dataset(df: pd.DataFrame, stats: Mapping[str, float], target_col: str, cfg, training: bool,
                    include_ids: bool = False):
    """tf.data pipeline identical to the canonical notebook (mild augmentation on train only)."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    df = df.reset_index(drop=True).copy()
    if cfg.fast_dev_run:
        df = df.iloc[: min(len(df), 96 if training else 48)].copy()
    lower, upper, median = float(stats["lower"]), float(stats["upper"]), float(stats["median"])
    size = cfg.image_size
    augmentation = keras.Sequential([
        layers.RandomRotation(0.015, fill_mode="reflect", seed=cfg.seed),
        layers.RandomTranslation(0.02, 0.02, fill_mode="reflect", seed=cfg.seed + 1),
        layers.RandomContrast(0.05, seed=cfg.seed + 2),
    ], name="mild_acquisition_augmentation")

    def _load(path_bytes) -> np.ndarray:
        if isinstance(path_bytes, np.ndarray):
            path_bytes = path_bytes.item()
        path = path_bytes.decode("utf-8") if isinstance(path_bytes, (bytes, bytearray, np.bytes_)) else str(path_bytes)
        img = load_rnflt_map(path)
        img = np.nan_to_num(img, nan=median, posinf=upper, neginf=lower)
        img = (np.clip(img, lower, upper) - lower) / max(upper - lower, 1e-8)
        img = cv2.resize(img.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
        return (np.repeat(img[..., None], 3, axis=-1) * 255.0).astype(np.float32)

    paths = df["path"].astype(str).to_numpy()
    labels = df[target_col].astype(np.float32).to_numpy()
    ids = df["sample_id"].astype(str).to_numpy()
    prep = backbone_preprocess(getattr(cfg, "backbone", "resnet50"))
    ds = tf.data.Dataset.from_tensor_slices((paths, labels, ids) if include_ids else (paths, labels))
    if training:
        ds = ds.shuffle(len(df), seed=cfg.seed, reshuffle_each_iteration=True)

    def load_pair(path, label):
        image = tf.numpy_function(_load, [path], tf.float32)
        image.set_shape((size, size, 3))
        if training:
            image = augmentation(image, training=True)
        return prep(image), label

    def load_triplet(path, label, sid):
        image, label = load_pair(path, label)
        return image, label, sid

    ds = ds.map(load_triplet if include_ids else load_pair, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(cfg.batch_size).prefetch(tf.data.AUTOTUNE), df
