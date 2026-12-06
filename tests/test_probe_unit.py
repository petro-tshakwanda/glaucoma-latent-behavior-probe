"""Fast unit tests (no TensorFlow model needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from glaucoma_probe.config import ExperimentConfig, load_config  # noqa: E402
from glaucoma_probe.evaluate import safe_auc, sensitivity_at_fpr, subgroup_false_alert_audit  # noqa: E402
from glaucoma_probe.perturb import CORRUPTION_TYPES, apply_corruption  # noqa: E402
from glaucoma_probe.probe import BehavioralIntegrityProbe, apply_nominal_repeat, empirical_percentile  # noqa: E402


@pytest.fixture
def fitted_probe():
    rng = np.random.default_rng(0)
    cfg = ExperimentConfig(pca_components=8, isolation_estimators=50)
    z = rng.normal(size=(300, 64))
    z_rep = z + rng.normal(scale=0.05, size=z.shape)
    q = rng.normal(size=(300, 4)); q_rep = q + rng.normal(scale=0.05, size=q.shape)
    return BehavioralIntegrityProbe(cfg).fit(z, z_rep, q, q_rep), rng


def test_config_defaults_match_reference_run():
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.yaml")
    assert cfg == ExperimentConfig()
    with pytest.raises(ValueError):
        ExperimentConfig(bis_state_weight=0.9).validate()


def test_empirical_percentile_bounds():
    ref = np.arange(10.0)
    assert np.allclose(empirical_percentile(np.array([-1, 4.5, 100]), ref), [0.0, 0.5, 1.0])


def test_bis_separates_shifted_latents(fitted_probe):
    probe, rng = fitted_probe
    nominal = rng.normal(size=(100, 64)); shifted = rng.normal(loc=3.0, size=(100, 64))
    q = rng.normal(size=(100, 4))
    bis_nom = probe.bis_from_components(probe.component_risks(nominal, q))
    bis_shift = probe.bis_from_components(probe.component_risks(shifted, q))
    assert bis_nom.mean() > bis_shift.mean() + 20
    assert np.all((bis_nom >= 0) & (bis_nom <= 100))


def test_weight_renormalisation_without_previous_visit(fitted_probe):
    probe, rng = fitted_probe
    comp = pd.DataFrame({"state_risk": [0.2], "delta_risk": [np.nan], "quality_risk": [0.2]})
    assert np.isclose(probe.bis_from_components(comp)[0], 80.0)


def test_alert_calibration_and_persistence(fitted_probe):
    probe, _ = fitted_probe
    probe.calibrate_alerts(np.linspace(0, 100, 1001), np.linspace(0, 1, 1001))
    assert np.isclose(probe.warning_threshold, 10.0) and np.isclose(probe.critical_threshold, 2.5)
    levels = probe.alert_levels(np.array([50, 9, 50, 9]), np.zeros(4), ["a"] * 4)
    assert list(levels) == ["normal", "watch", "normal", "alert"]  # 2 of last 3 -> alert


@pytest.mark.parametrize("kind", CORRUPTION_TYPES)
def test_corruptions_stay_in_range_and_are_seeded(kind):
    img = np.random.default_rng(1).uniform(size=(64, 64)).astype(np.float32)
    a = apply_corruption(img, kind, 0.7, np.random.default_rng(5))
    b = apply_corruption(img, kind, 0.7, np.random.default_rng(5))
    assert a.shape == img.shape and a.min() >= 0 and a.max() <= 1
    assert np.array_equal(a, b)
    assert not np.allclose(a, img)


def test_nominal_repeat_is_mild():
    img = np.random.default_rng(2).uniform(size=(64, 64)).astype(np.float32)
    rep = apply_nominal_repeat(img, np.random.default_rng(3))
    assert np.abs(rep - img).mean() < 0.35


def test_metric_helpers():
    y = np.array([0, 0, 1, 1]); s = np.array([0.1, 0.2, 0.8, 0.9])
    assert safe_auc(y, s) == 1.0 and sensitivity_at_fpr(y, s, 0.05) == 1.0
    audit = subgroup_false_alert_audit(pd.DataFrame({"bis": [5, 50, 50, 50], "male": [1, 1, 0, 0], "race": ["x"] * 4, "age": [40, 50, 60, 70]}), 10)
    assert set(audit.attribute) == {"sex", "race", "age_group"}
