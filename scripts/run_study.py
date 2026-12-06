#!/usr/bin/env python
"""One-command, resumable runner for Study 1 (reference) and Study 2 (extended validation).
Works the same on Google Colab, Windows 11 (PowerShell) and Linux.

  python scripts/run_study.py --study 1 --data-dir data/harvard_gdp --out runs --accept-license
  python scripts/run_study.py --study 2 --profile full  --data-dir data/harvard_gdp --out runs --accept-license
  python scripts/run_study.py --study 2 --profile quick --data-dir data/harvard_gdp --out runs --accept-license
  python scripts/run_study.py --study 2 --profile smoke --data-dir data/synthetic --out runs     # offline test

Completed stages are marked with .done_<stage> files, so re-running the same command
after an interruption (e.g. a Colab disconnect) resumes where it stopped.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

STUDY1_STAGES = ["03_train_clinical", "04_fit_probe", "05_stress_benchmark", "06_extended_analyses", "07_report"]
STUDY2_STAGES = ["03_train_clinical", "04_fit_probe", "05_stress_benchmark", "06_extended_analyses",
                 "08_progression_vs_drift", "09_weight_lofo", "10_repeat_sensitivity", "11_population_shift"]
PROFILES = {  # (backbone, seed, train_stratum)
    "full": [("resnet50", s, "all") for s in (2026, 2027, 2028, 2029, 2030)]
            + [("densenet121", s, "all") for s in (2026, 2027, 2028)] + [("resnet50", 2026, "age_le_median")],
    "quick": [("resnet50", s, "all") for s in (2026, 2027)] + [("densenet121", 2026, "all")] + [("resnet50", 2026, "age_le_median")],
    "smoke": [("resnet50", s, "all") for s in (2026, 2027)] + [("densenet121", 2026, "all")] + [("resnet50", 2026, "age_le_median")],
}


def run(cmd: list[str]) -> None:
    print("\n>>", " ".join(cmd), flush=True)
    t = time.time()
    subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"   finished in {(time.time() - t) / 60:.1f} min", flush=True)


def stage(run_dir: Path, name: str, cmd: list[str]) -> None:
    marker = run_dir / f".done_{name}"
    if marker.exists():
        print(f"-- skip {run_dir.name}/{name} (done)"); return
    run(cmd)
    run_dir.mkdir(parents=True, exist_ok=True); marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


def one_run(run_dir: Path, data_dir: str, config: str, sets: list[str], stages: list[str], offline: bool) -> None:
    prep = [PY, "scripts/02_prepare_index.py", "--data-dir", data_dir, "--run-dir", str(run_dir), "--config", config]
    if sets:
        prep += ["--set", *sets]
    if offline:
        prep.append("--no-official-metadata")
    stage(run_dir, "02_prepare_index", prep)
    for s in stages:
        stage(run_dir, s, [PY, f"scripts/{s}.py", "--run-dir", str(run_dir)])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--study", type=int, choices=[1, 2], required=True)
    p.add_argument("--profile", choices=list(PROFILES), default="full")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", default="runs")
    p.add_argument("--accept-license", action="store_true")
    p.add_argument("--archive", default=None, help="already-downloaded Harvard-GDP dataset.zip")
    p.add_argument("--only", default=None, help="run a single named run, e.g. resnet50_seed2027")
    a = p.parse_args()
    smoke = a.profile == "smoke"

    if not (Path(a.data_dir) / "rnflt_maps").exists() or len(list((Path(a.data_dir) / "rnflt_maps").glob("data_*.npz"))) < (80 if smoke else 1000):
        dl = [PY, "scripts/01_download_data.py", "--data-dir", a.data_dir]
        dl += ["--synthetic", "80"] if smoke else (["--accept-license"] if a.accept_license else []) + (["--archive", a.archive] if a.archive else [])
        run(dl)

    if a.study == 1:
        cfg = "configs/smoke_test.yaml" if smoke else "configs/default.yaml"
        one_run(Path(a.out) / "study1_reference", a.data_dir, cfg, [], STUDY1_STAGES, smoke)
        print(f"\nStudy 1 done: {Path(a.out) / 'study1_reference' / 'reports' / 'run_summary.md'}"); return

    cfg = "configs/smoke_study2.yaml" if smoke else "configs/study2.yaml"
    root = Path(a.out) / ("study2_smoke" if smoke else "study2")
    for backbone, seed, stratum in PROFILES[a.profile]:
        name = f"{backbone}_seed{seed}" + ("_ageshift" if stratum != "all" else "")
        if a.only and a.only != name:
            continue
        print(f"\n================ {name} ================", flush=True)
        one_run(root / name, a.data_dir, cfg, [f"backbone={backbone}", f"seed={seed}", f"train_stratum={stratum}"], STUDY2_STAGES, smoke)
    run([PY, "scripts/12_aggregate_study2.py", "--study-root", str(root)])
    print(f"\nStudy 2 done. Paper assets: {ROOT / 'paper' / 'generated'}; per-run tables: {root}")


if __name__ == "__main__":
    main()
