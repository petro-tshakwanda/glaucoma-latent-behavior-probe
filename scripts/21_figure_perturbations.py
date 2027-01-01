#!/usr/bin/env python
"""Step 21 - figure of the simulated acquisition perturbations and structural thinning at
three severities (manuscript Figure 4).

By default the perturbations are drawn on a SYNTHETIC RNFLT-like template (no patient data), so
the figure can be published under the article's CC BY licence; Harvard-GDP maps are licensed
CC BY-NC-ND and adapted versions of them should not be redistributed. --map draws them on one
real map for the authors' own inspection only (the output is then marked 'not for publication').

  python scripts/21_figure_perturbations.py --out paper/generated/fig_perturbation_examples.png
  python scripts/21_figure_perturbations.py --map data/harvard_gdp/rnflt_maps/data_0001.npz --out /tmp/check.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from glaucoma_probe.perturb import ORIGINAL_FAMILIES, OCT_FAMILIES, apply_corruption  # noqa: E402
from glaucoma_probe.probe import apply_nominal_repeat  # noqa: E402
from glaucoma_probe.revision import apply_progression  # noqa: E402

STATS = {"lower": -2.0, "upper": 210.0, "median": 58.86}   # training statistics of the reference run (Section 2.3)
NAMES = {"gaussian_noise": "Gaussian\nnoise", "blur": "Blur", "intensity_drift": "Intensity\ndrift", "rotation": "Rotation",
         "occlusion": "Occlusion", "sector_dropout": "Sector\ndropout", "segmentation_failure": "Segmentation\nfailure",
         "motion_artifact": "Motion /\nblink", "signal_attenuation": "Signal\nattenuation", "decentration": "Decen-\ntration",
         "vendor_shift": "Vendor\nshift", "shadow_artifact": "Shadow\nartefact"}


def synthetic_template(size=225, seed=3):
    """RNFLT-like en-face map in micrometres: optic disc at the centre, thick superior and inferior
    arcuate bundles converging temporally, thin nasal and temporal sectors. Not patient data."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    c = size / 2
    r = np.hypot(yy - c, xx - c) / c
    ang = np.arctan2(-(yy - c), xx - c)          # 0 = temporal (right), +90 = superior
    arc = np.exp(-((np.abs(ang) - np.deg2rad(60)) ** 2) / (2 * np.deg2rad(28) ** 2))
    radial = np.exp(-((r - 0.42) ** 2) / (2 * 0.22 ** 2))
    um = 45 + 120 * arc * radial + 25 * radial
    um[r < 0.13] = 5 + 30 * (r[r < 0.13] / 0.13)
    um = um + rng.normal(0, 3, um.shape)
    return np.clip(um, 0, None).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="paper/generated/fig_perturbation_examples.png")
    ap.add_argument("--map", default=None)
    a = ap.parse_args()
    if a.map:
        um = np.load(a.map)["rnflt"].astype(np.float32)
        um = np.where(np.isfinite(um), um, STATS["median"])
    else:
        um = synthetic_template()
    lo, hi = STATS["lower"], STATS["upper"]
    img = (np.clip(um, lo, hi) - lo) / (hi - lo)
    sev = (0.2, 0.6, 1.0)
    rows = [("Benign\nrepeat\n(×1, ×2, ×3)", lambda s, rng: apply_nominal_repeat(img, rng, {0.2: 1, 0.6: 2, 1.0: 3}[s]))]
    rows += [(NAMES[f], (lambda f: lambda s, rng: apply_corruption(img, f, s, rng, STATS))(f)) for f in ORIGINAL_FAMILIES + OCT_FAMILIES]
    rows += [("Diffuse\nthinning\n(20%)", lambda s, rng: apply_progression(img, "diffuse", {"loss": 0.2}, s, 0.0, STATS)[0]),
             ("Wedge\ndefect\n(40°, 50%)", lambda s, rng: apply_progression(img, "wedge", {"width": 40, "depth": 0.5}, s, np.deg2rad(-70), STATS)[0])]
    half = (len(rows) + 1) // 2
    fig, axes = plt.subplots(half, 9, figsize=(7.2, 0.9 * half + 0.55), gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.75, 1, 1, 1, 1]})
    col = lambda block, j: 5 * block + j
    for k, (name, fn) in enumerate(rows):
        block, r = divmod(k, half)
        ax0 = axes[r, col(block, 0)]
        ax0.imshow(img * (hi - lo) + lo, cmap="jet", vmin=0, vmax=180)
        ax0.set_ylabel(name, fontsize=6, rotation=0, ha="right", va="center", labelpad=2)
        for j, s in enumerate(sev):
            out = fn(s, np.random.default_rng(100 + k))
            axes[r, col(block, 1 + j)].imshow(out * (hi - lo) + lo, cmap="jet", vmin=0, vmax=180)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.3)
    for r in range(half):
        axes[r, 4].axis("off")
    for k in range(len(rows), 2 * half):
        block, r = divmod(k, half)
        for j in range(4):
            axes[r, col(block, j)].axis("off")
    for block in range(2):
        for j, t in enumerate(("clean", "s = 0.2", "s = 0.6", "s = 1.0")):
            axes[0, col(block, j)].set_title(t, fontsize=7)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.955, bottom=0.07, wspace=0.05, hspace=0.08)
    cax = fig.add_axes([0.35, 0.025, 0.3, 0.012])
    sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(0, 180))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("RNFL thickness (µm)" + ("" if not a.map else "  - real map, NOT FOR PUBLICATION"), fontsize=7)
    cb.ax.tick_params(labelsize=6)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=300)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
