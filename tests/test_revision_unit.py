"""Unit tests of the revision analyses (step 18) and of the progression generator (no TensorFlow needed)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from glaucoma_probe import revision as V  # noqa: E402
from test_review_unit import _setup  # noqa: E402


def test_revision_cpu_analyses():
    cfg, probe, scores, lat, train, val, val_bis = _setup()
    comps = V.comparator_scores(scores, lat, probe, train, val, 1.0)
    assert np.allclose((1 - comps["BIS (proposed)"][1]) * 100, val_bis)        # same BIS as the published calibration
    cmp = V.paired_comparison(scores, comps, iters=50)
    assert len(cmp) == len(comps) and cmp.auroc.between(0, 1).all()
    ref = cmp.set_index("score").loc["PCA residual"]
    assert ref.diff_auroc_lo <= ref.diff_auroc + 1e-9 <= ref.diff_auroc_hi + 2e-9
    comp, size = V.calibration_reliability(scores, val_bis, iters=50, sizes=(10, None))
    assert set(comp.calibration_set) == {"clean + repeat (published)", "repeat only", "clean only"}
    assert (comp.far_lo <= comp.observed_far + 1e-12).all() and size.median_far.between(0, 1).all()
    counts, per, risk = V.early_warning(scores, probe.warning_threshold, iters=50)
    assert counts.drop(columns="family").to_numpy().sum() == scores.trajectory_id.nunique()
    assert risk.risk_after_alert.between(0, 1).all()
    att = V.alert_attribution(scores, probe.warning_threshold)
    assert np.allclose(att[[c for c in ("state", "change", "quality") if c in att]].sum(axis=1), 1.0)


def test_progression_generator_and_recalibration():
    img = np.full((64, 64), 0.5, np.float32)
    stats = {"lower": 0.0, "upper": 200.0}
    d, loss = V.apply_progression(img, "diffuse", {"loss": 0.2}, 1.0, 0.0, stats)
    assert np.allclose(d, 0.4) and abs(loss - 20.0) < 1e-4
    w1, _ = V.apply_progression(img, "wedge", {"width": 40, "depth": 0.5}, 0.4, 1.0, stats)
    w2, _ = V.apply_progression(img, "wedge", {"width": 40, "depth": 0.5}, 1.0, 1.0, stats)
    assert np.all(w2 <= w1 + 1e-7) and (w2 < 0.49).any()                 # deepens in place at a fixed position
    cfg, probe, scores, lat, train, val, val_bis = _setup()
    p = V.recalibrated_probe(probe, val, replace_reference=True)
    assert p.warning_threshold is not None and p is not probe and probe.reference["delta_l2"] is not p.reference["delta_l2"]
    b = V.rescore_stress(probe, scores, lat)
    assert np.allclose(b, scores.bis.to_numpy())                          # unchanged probe reproduces the saved BIS
