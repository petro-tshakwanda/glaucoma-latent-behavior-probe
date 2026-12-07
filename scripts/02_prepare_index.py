#!/usr/bin/env python
"""Step 2 - index the maps, hash every file, make the patient-level split and
compute training-only intensity statistics.

  python scripts/02_prepare_index.py --data-dir data/harvard_gdp --run-dir runs/main
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from glaucoma_probe.cli import base_parser, setup  # noqa: E402
from glaucoma_probe.data import assign_splits, fill_sex_from_metadata, index_harvard_gdp, load_hf_metadata, target_column, validate_split_integrity  # noqa: E402
from glaucoma_probe.preprocess import compute_training_intensity_stats  # noqa: E402
from glaucoma_probe.utils import environment_snapshot, save_json, save_table  # noqa: E402

p = base_parser(__doc__)
p.add_argument("--data-dir", required=True)
p.add_argument("--no-official-metadata", action="store_true", help="Skip the Hugging Face metadata lookup (offline)")
a = p.parse_args()
cfg, d = setup(a)

target = target_column(cfg.clinical_task)
idx = index_harvard_gdp(Path(a.data_dir))
meta = None if a.no_official_metadata else load_hf_metadata(d.root / "hf_cache")
idx = fill_sex_from_metadata(idx, meta)
idx, split_source = assign_splits(idx, meta, target, cfg.effective_split_seed)
idx = idx[idx[target].notna()].reset_index(drop=True)
validate_split_integrity(idx, target)
stratum_info = {"train_stratum": cfg.train_stratum}
if cfg.train_stratum == "age_le_median":
    # Population-shift experiment: train and validate on the younger half only; keep the FULL test set,
    # so the probe can be evaluated on in-stratum (younger) and out-of-stratum (older) test patients.
    cut = float(idx.loc[idx.split == "train", "age"].median())
    idx["age_stratum"] = np.where(idx["age"] <= cut, "in_stratum_younger", "out_of_stratum_older")
    drop = idx.split.isin(["train", "val"]) & (idx["age_stratum"] != "in_stratum_younger")
    idx = idx[~drop].reset_index(drop=True)
    stratum_info.update({"age_cut_years": cut, "train_n": int((idx.split == "train").sum()), "val_n": int((idx.split == "val").sum())})
    validate_split_integrity(idx, target)
elif cfg.train_stratum != "all":
    raise ValueError(f"Unknown train_stratum {cfg.train_stratum!r}")
save_table(idx, d.root / "index.csv")
stats = compute_training_intensity_stats(idx, max_files=80 if cfg.fast_dev_run else None)
save_json(stats, d.root / "intensity_stats.json")
save_json({"split_source": split_source, "target_column": target, **stratum_info,
           "counts": idx.groupby(["split", target]).size().rename("n").reset_index().to_dict("records")}, d.root / "split_summary.json")
save_json(environment_snapshot(cfg), d.root / "environment.json")
print(idx.groupby(["split", target]).size())
print("split source:", split_source, "| intensity stats:", stats)
