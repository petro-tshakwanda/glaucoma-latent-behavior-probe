#!/usr/bin/env python
"""Build EXAMPLE Study 3 manifests from Harvard-GDP (or synthetic) test maps, to rehearse the
real-data pipeline end to end. The scans are simulated (benign repeats, a vendor change and
structural thinning applied to real maps): use them to test the workflow only, never as results.

  python scripts/15_make_example_manifests.py --run-dir runs/study2/resnet50_seed2026 --out data/example_site
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from glaucoma_probe.perturb import apply_corruption  # noqa: E402
from glaucoma_probe.preprocess import load_rnflt_map, normalize_map_01  # noqa: E402
from glaucoma_probe.probe import apply_nominal_repeat  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--run-dir", required=True); p.add_argument("--out", required=True)
p.add_argument("--n-eyes", type=int, default=40); p.add_argument("--repeat-scale", type=float, default=1.5)
a = p.parse_args()
run = Path(a.run_dir); out = Path(a.out); (out / "maps").mkdir(parents=True, exist_ok=True)
stats = json.loads((run / "intensity_stats.json").read_text()); lo, hi = stats["lower"], stats["upper"]
idx = pd.read_csv(run / "index.csv"); te = idx[idx.split == "test"].head(a.n_eyes)
rng = np.random.default_rng(7)


def save(img01, name):
    np.savez_compressed(out / "maps" / name, rnflt=(img01 * (hi - lo) + lo).astype(np.float32)); return f"maps/{name}"


rep_rows, long_rows = [], []
for k, row in enumerate(te.itertuples()):
    clean = normalize_map_01(load_rnflt_map(row.path), stats)
    for r in range(3):  # repeat session: 3 scans, real-looking variability at --repeat-scale
        img = clean if r == 0 else apply_nominal_repeat(clean, rng, a.repeat_scale)
        rep_rows.append({"patient_id": f"P{k:03d}", "eye_id": f"P{k:03d}_OD", "session_id": f"S{k:03d}", "visit_time": "2026-01-01",
                         "image_path": save(img, f"rep_{k:03d}_{r}.npz")})
    device_change = k % 3 == 0; progressing = k % 4 == 1
    for v in range(5):  # longitudinal: 5 visits, 6 months apart
        img = apply_nominal_repeat(clean, rng, a.repeat_scale)
        if progressing:
            img = apply_corruption(img, "progression_diffuse", v / 4 * 0.6, rng, stats)
        if device_change and v >= 3:
            img = apply_corruption(img, "vendor_shift", 0.6, rng, stats)
        long_rows.append({"patient_id": f"P{k:03d}", "eye_id": f"P{k:03d}_OD", "visit_time": f"{2026 + v // 2}-{1 + 6 * (v % 2):02d}-01",
                          "image_path": save(img, f"long_{k:03d}_{v}.npz"), "device": "deviceB" if device_change and v >= 3 else "deviceA",
                          "glaucoma": int(row.glaucoma), "progression": int(progressing), "quality_flag": 0})
pd.DataFrame(rep_rows).to_csv(out / "repeats.csv", index=False)
pd.DataFrame(long_rows).to_csv(out / "longitudinal.csv", index=False)
print(f"Example manifests (SIMULATED, for rehearsal only): {out/'repeats.csv'} ({len(rep_rows)} scans), {out/'longitudinal.csv'} ({len(long_rows)} scans)")
