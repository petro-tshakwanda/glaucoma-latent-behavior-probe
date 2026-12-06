"""Shared command-line handling for the pipeline scripts."""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import ExperimentConfig, load_config
from .utils import RunDirs, load_json, save_json, seed_everything


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--run-dir", required=True, help="Directory holding this run's artifacts (created if absent).")
    p.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml values).")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Override config fields, e.g. --set seed=7 fast_dev_run=true")
    return p


def setup(args) -> tuple[ExperimentConfig, RunDirs]:
    dirs = RunDirs(args.run_dir)
    cfg_path = dirs.root / "config.json"
    if cfg_path.exists() and args.config is None and not args.set:
        cfg = ExperimentConfig(**load_json(cfg_path))  # later stages reuse the frozen config
    else:
        cfg = load_config(args.config, args.set)
        save_json(cfg.to_dict(), cfg_path)
    seed_everything(cfg.seed)
    return cfg, dirs


def require(path: Path, stage: str) -> Path:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run {stage} first.")
    return Path(path)
