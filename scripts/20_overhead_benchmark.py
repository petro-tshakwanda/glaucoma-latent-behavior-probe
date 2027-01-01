#!/usr/bin/env python
"""Step 20 - computational overhead of the monitoring probe relative to the classifier.

Times, on the machine it runs on (GPU if TensorFlow sees one), the classifier's forward pass
and the probe's scoring of one acquisition (projection, Mahalanobis, Isolation Forest, quality
descriptors, change risk, BIS), and reports memory and operation counts.

  python scripts/20_overhead_benchmark.py --run-dir runs/study2/resnet50_seed2026
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402

from glaucoma_probe.cli import base_parser, require, setup  # noqa: E402
from glaucoma_probe.model import latent_and_logit_model  # noqa: E402
from glaucoma_probe.preprocess import backbone_preprocess, load_rnflt_map, normalize_map_01, quality_features, to_model_input  # noqa: E402
from glaucoma_probe.utils import load_json, save_json  # noqa: E402

p = base_parser(__doc__)
p.add_argument("--repeats", type=int, default=50)
a = p.parse_args()
cfg, d = setup(a)
idx = pd.read_csv(require(d.root / "index.csv", "02_prepare_index.py"))
stats = load_json(d.root / "intensity_stats.json")
model = keras.models.load_model(d.checkpoints / "clinical_final.keras")
joint = latent_and_logit_model(model)
probe = joblib.load(d.probe / "behavioral_integrity_probe.joblib")
prep = backbone_preprocess(getattr(cfg, "backbone", "resnet50"))
maps = [normalize_map_01(load_rnflt_map(pth), stats) for pth in idx[idx.split == "test"].path.head(64)]
gpu = tf.config.list_physical_devices("GPU")


def timed(fn, n):
    fn()  # warm-up
    t = []
    for _ in range(n):
        s = time.perf_counter(); fn(); t.append(time.perf_counter() - s)
    return float(np.median(t) * 1000), float(np.percentile(t, 95) * 1000)


x1 = prep(np.stack([to_model_input(maps[0], cfg.image_size)]))
x32 = prep(np.stack([to_model_input(m, cfg.image_size) for m in maps[:32]]))
res = {"device": "GPU: " + gpu[0].name if gpu else "CPU", "cpu_count": os.cpu_count(), "tensorflow": tf.__version__,
       "backbone": getattr(cfg, "backbone", "resnet50"), "classifier_parameters": int(model.count_params())}
res["preprocess_ms"] = timed(lambda: prep(np.stack([to_model_input(maps[0], cfg.image_size)])), a.repeats)[0]
res["classifier_forward_batch1_ms"], res["classifier_forward_batch1_p95_ms"] = timed(lambda: joint(x1, training=False), a.repeats)
res["classifier_forward_batch32_ms_per_image"] = timed(lambda: joint(x32, training=False), max(5, a.repeats // 5))[0] / 32
z, _ = joint(x32, training=False)
z = np.asarray(z)
q = np.asarray([list(quality_features(m).values()) for m in maps[:32]], float)
res["quality_descriptors_ms"] = timed(lambda: quality_features(maps[0]), a.repeats)[0]
res["probe_scoring_batch1_ms"], res["probe_scoring_batch1_p95_ms"] = timed(
    lambda: probe.bis_from_components(probe.component_risks(z[:1], q[:1], previous_latents=z[1:2])), a.repeats)
res["probe_scoring_batch32_ms_per_acquisition"] = timed(
    lambda: probe.bis_from_components(probe.component_risks(z, q, previous_latents=z[::-1])), max(5, a.repeats // 5))[0] / 32
f = d.probe / "behavioral_integrity_probe.joblib"
res["probe_file_mb"] = round(f.stat().st_size / 1e6, 2)
pdim, k = z.shape[1], probe.pca.n_components_
res["probe_linear_ops_per_acquisition"] = int(2 * pdim * k + 2 * k * k)   # standardize+project, Mahalanobis (multiply-adds)
res["isolation_forest_trees"] = int(len(probe.isolation.estimators_) + len(probe.quality_isolation.estimators_))
res["probe_reference_vectors_kb"] = round(sum(v.nbytes for v in probe.reference.values()) / 1e3, 1)
res["probe_overhead_vs_forward_batch1_percent"] = round(100 * (res["probe_scoring_batch1_ms"] + res["quality_descriptors_ms"]) / res["classifier_forward_batch1_ms"], 1)
out = d.root / "revision"
out.mkdir(exist_ok=True)
save_json(res, out / "overhead.json")
for kk, vv in res.items():
    print(f"{kk:48s} {vv}")
