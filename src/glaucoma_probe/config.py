"""Experiment configuration.

Default values are identical to the canonical notebook run reported in the
manuscript (run id 20260628T032927Z). Any field can be overridden from a YAML
file (``--config``) or from the command line (``--set key=value``).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, asdict, fields
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class ExperimentConfig:
    seed: int = 2026
    dataset_name: str = "harvard_gdp"
    clinical_task: str = "glaucoma_detection"  # or progression_md, progression_vfi, ...
    image_size: int = 224
    batch_size: int = 16
    head_epochs: int = 12
    finetune_epochs: int = 20
    head_learning_rate: float = 1e-3
    finetune_learning_rate: float = 1e-5
    weight_decay: float = 1e-4
    dropout: float = 0.30
    label_smoothing: float = 0.0
    unfreeze_last_n: int = 40
    early_stopping_patience: int = 6
    pca_components: int = 48
    isolation_estimators: int = 400
    bis_state_weight: float = 0.65
    bis_delta_weight: float = 0.25
    bis_quality_weight: float = 0.10
    warning_nominal_fpr: float = 0.10
    critical_nominal_fpr: float = 0.025
    uncertainty_escalation_quantile: float = 0.90
    min_visits: int = 3
    trajectory_visits: int = 6
    max_test_trajectories: int = 60
    bootstrap_iterations: int = 1000
    pretrained: bool = True          # ImageNet initialisation; False only for offline smoke tests
    fast_dev_run: bool = False       # smoke test only; never report its metrics
    # ---- Study 2 extensions (defaults reproduce the Study 1 reference run exactly)
    backbone: str = "resnet50"               # resnet50 | densenet121
    split_seed: int = -1                     # -1: use `seed` (Study 1); fixed value keeps one split across training seeds
    nominal_trajectories_per_source: int = 1 # Study 2: 12 (= number of families) -> prevalence 0.5
    perturbation_set: str = "original"       # original (6 families) | extended (12 families)
    include_progression: bool = False        # simulated structural RNFL thinning trajectories
    train_stratum: str = "all"               # all | age_le_median (population-shift experiment)
    target_sensitivity: float = 0.85         # high-sensitivity clinical operating point (chosen on validation)
    repeat_scale: float = 1.0                # magnitude of benign re-acquisition variability

    @property
    def effective_split_seed(self) -> int:
        return self.seed if self.split_seed < 0 else self.split_seed

    def validate(self) -> None:
        weights = self.bis_state_weight + self.bis_delta_weight + self.bis_quality_weight
        if not np.isclose(weights, 1.0):
            raise ValueError(f"BIS weights must sum to 1.0; received {weights:.6f}.")
        if self.critical_nominal_fpr >= self.warning_nominal_fpr:
            raise ValueError("critical_nominal_fpr must be smaller than warning_nominal_fpr.")
        if self.min_visits < 3:
            raise ValueError("The protocol requires at least three visits per trajectory.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce(value: str, target_type: Any) -> Any:
    if target_type in (bool, "bool"):
        return str(value).lower() in {"1", "true", "yes", "y"}
    if target_type in (int, "int"):
        return int(value)
    if target_type in (float, "float"):
        return float(value)
    return value


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> ExperimentConfig:
    values: dict[str, Any] = {}
    if path is not None:
        import yaml
        with open(path, "r", encoding="utf-8") as handle:
            values.update(yaml.safe_load(handle) or {})
    type_map = {f.name: f.type for f in fields(ExperimentConfig)}
    for item in overrides or []:
        key, _, raw = item.partition("=")
        if key not in type_map:
            raise KeyError(f"Unknown config key: {key}")
        values[key] = _coerce(raw, type_map[key])
    unknown = set(values) - set(type_map)
    if unknown:
        raise KeyError(f"Unknown config keys: {sorted(unknown)}")
    for key, raw in list(values.items()):
        values[key] = _coerce(raw, type_map[key]) if isinstance(raw, str) and type_map[key] != "str" else raw
    cfg = ExperimentConfig(**values)
    cfg.validate()
    return cfg


def replace(cfg: ExperimentConfig, **changes: Any) -> ExperimentConfig:
    new = dataclasses.replace(cfg, **changes)
    new.validate()
    return new
