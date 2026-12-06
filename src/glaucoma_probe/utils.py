"""Reproducibility, I/O and provenance helpers."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and TensorFlow and request deterministic TF kernels."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception as exc:  # pragma: no cover - depends on TF build
            warnings.warn(f"TensorFlow op determinism could not be enabled: {exc}")
    except ImportError:  # probe-only use without TF
        pass


def json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (np.integer, np.floating, np.bool_)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if dataclasses.is_dataclass(obj):
        return dataclasses.asdict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_json(obj: Any, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, default=json_default), encoding="utf-8")
    tmp.replace(path)
    return path


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_table(df: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def sha256_file(path: Path, block_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(block_size):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def environment_snapshot(config: Any) -> dict[str, Any]:
    snap: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "git_commit": git_commit(),
        "config": dataclasses.asdict(config) if dataclasses.is_dataclass(config) else config,
    }
    try:
        import tensorflow as tf
        snap["tensorflow"] = tf.__version__
        snap["gpu_devices"] = [str(x) for x in tf.config.list_physical_devices("GPU")]
    except ImportError:
        snap["tensorflow"] = None
    try:
        snap["pip_freeze"] = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True, timeout=120).splitlines()
    except Exception as exc:
        snap["pip_freeze_error"] = str(exc)
    return snap


class RunDirs:
    """Standard layout of one experiment run directory."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.checkpoints = self.root / "checkpoints"
        self.figures = self.root / "figures"
        self.tables = self.root / "tables"
        self.metrics = self.root / "metrics"
        self.latents = self.root / "latents"
        self.probe = self.root / "probe"
        self.reports = self.root / "reports"
        self.logs = self.root / "logs"
        for p in (self.checkpoints, self.figures, self.tables, self.metrics, self.latents, self.probe, self.reports, self.logs):
            p.mkdir(parents=True, exist_ok=True)


def build_run_manifest(run_dir: Path, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    run_dir = Path(run_dir)
    files = []
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path.name != "run_manifest.json":
            files.append({"relative_path": str(path.relative_to(run_dir)), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)})
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "git_commit": git_commit(), "files": files}
    manifest.update(extra or {})
    return manifest
