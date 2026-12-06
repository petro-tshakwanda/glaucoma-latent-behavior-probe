#!/usr/bin/env python
"""Step 1 - download Harvard-GDP and extract the 1,000 RNFLT maps.

Example:
  python scripts/01_download_data.py --data-dir data/harvard_gdp --accept-license
  python scripts/01_download_data.py --data-dir data/harvard_gdp --archive /path/to/dataset.zip --accept-license
  python scripts/01_download_data.py --data-dir data/synthetic --synthetic 120   # offline smoke test only
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from glaucoma_probe.data import download_harvard_gdp, make_synthetic_harvard_like  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--data-dir", required=True)
p.add_argument("--archive", default=None, help="Path to an already-downloaded official dataset.zip")
p.add_argument("--accept-license", action="store_true", help="Confirm you accept CC BY-NC-ND 4.0 terms of Harvard-GDP")
p.add_argument("--synthetic", type=int, default=0, help="Write N synthetic maps instead (tests only; no clinical meaning)")
a = p.parse_args()

if a.synthetic:
    root = make_synthetic_harvard_like(Path(a.data_dir), n=a.synthetic)
else:
    root = download_harvard_gdp(Path(a.data_dir), a.archive, accept_license=a.accept_license)
n = len(list(Path(root).rglob("data_*.npz")))
print(f"RNFLT maps available: {n} under {root}")
