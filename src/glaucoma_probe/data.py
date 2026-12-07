"""Dataset acquisition, indexing and patient-level splitting.

Harvard-GDP (Luo et al., ICCV 2023) is distributed on Hugging Face as a single
multi-gigabyte archive (``Dataset/dataset.zip``). Only the 1,000 RNFLT maps
(``data_####.npz``) are extracted. Licence: CC BY-NC-ND 4.0, research use only.
"""
from __future__ import annotations

import re
import shutil
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .utils import sha256_file

HARVARD_GDP_REPO = "harvardairobotics/Harvard-GDP"
HARVARD_GDP_ARCHIVE_FILE = "Dataset/dataset.zip"
GRAPE_COLLECTION_DOI = "10.6084/m9.figshare.c.6406319"

PROGRESSION_NAMES = [
    "progression_md",
    "progression_vfi",
    "progression_td_pointwise",
    "progression_md_fast",
    "progression_md_fast_no_p_cut",
    "progression_td_pointwise_no_p_cut",
]


# --------------------------------------------------------------------------- download
def _select_rnflt_members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    pattern = re.compile(r"data_\d{4}\.npz", flags=re.IGNORECASE)
    members = [m for m in archive.infolist() if not m.is_dir() and pattern.fullmatch(Path(m.filename).name) and "rnflt" in m.filename.lower()]
    if not members:
        members = [m for m in archive.infolist() if not m.is_dir() and pattern.fullmatch(Path(m.filename).name)]
    return sorted(members, key=lambda m: Path(m.filename).name)


def extract_rnflt_maps(archive_path: Path, target_dir: Path) -> Path:
    output_dir = Path(target_dir) / "rnflt_maps"
    output_dir.mkdir(parents=True, exist_ok=True)
    if len(list(output_dir.glob("data_*.npz"))) >= 1000:
        print(f"Using already-extracted RNFLT maps in {output_dir}")
        return Path(target_dir)
    with zipfile.ZipFile(archive_path) as archive:
        members = _select_rnflt_members(archive)
        if not members:
            raise FileNotFoundError("No data_####.npz files found; is this the official Harvard-GDP dataset.zip?")
        print(f"Extracting {len(members)} RNFLT maps from {archive_path} ...")
        for member in members:
            destination = output_dir / Path(member.filename).name
            if destination.exists() and destination.stat().st_size == member.file_size:
                continue
            tmp = destination.with_suffix(destination.suffix + ".part")
            with archive.open(member) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)
            tmp.replace(destination)
    extracted = sorted(output_dir.glob("data_*.npz"))
    if len(extracted) != len(members):
        raise IOError(f"Extraction check failed: {len(extracted)} files, {len(members)} expected.")
    return Path(target_dir)


def download_harvard_gdp(target_dir: Path, archive_path: str | Path | None = None, accept_license: bool = False) -> Path:
    """Download (or reuse) the official archive and extract the RNFLT maps.

    The licence must be accepted explicitly by the person running the code
    (``--accept-license`` on the command line).
    """
    if not accept_license:
        raise RuntimeError(
            "Harvard-GDP is licensed CC BY-NC-ND 4.0 (non-commercial research only). Read the terms at "
            "https://huggingface.co/datasets/harvardairobotics/Harvard-GDP and re-run with --accept-license."
        )
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    if len(list(target_dir.rglob("data_*.npz"))) >= 1000:
        return target_dir
    if archive_path is None:
        from huggingface_hub import hf_hub_download
        print("Downloading the official Harvard-GDP archive (~9.5 GB). This can take a while.")
        archive_path = hf_hub_download(
            repo_id=HARVARD_GDP_REPO, repo_type="dataset", filename=HARVARD_GDP_ARCHIVE_FILE,
            local_dir=str(target_dir / "_official_archive"),
        )
    archive_path = Path(archive_path).expanduser()
    if not archive_path.exists():
        raise FileNotFoundError(archive_path)
    free = shutil.disk_usage(target_dir).free
    if free < 3 * (1 << 30):
        warnings.warn(f"Low free disk space before extraction: {free / (1 << 30):.1f} GiB")
    return extract_rnflt_maps(archive_path, target_dir)


# --------------------------------------------------------------------------- indexing
def _scalar(value: Any, default: Any = np.nan) -> Any:
    if value is None:
        return default
    arr = np.asarray(value)
    if arr.size == 0:
        return default
    item = arr.reshape(-1)[0]
    if isinstance(item, bytes):
        return item.decode("utf-8", errors="replace")
    if isinstance(item, np.generic):
        return item.item()
    return item


SEX_KEYS = ("male", "gender", "sex")
SEX_CODING: dict[str, int] = {}  # optional numeric coding override, e.g. {"0": 0, "1": 1} meaning code -> male flag


def _sex_to_male(data, keys) -> float:
    """Return 1 (male), 0 (female) or NaN. Reads whichever of male/gender/sex the file has.
    String values (male/female/m/f) are decoded directly; numeric codes need SEX_CODING
    (set from the dataset card with --sex-coding) unless the key is 'male'."""
    for key in SEX_KEYS:
        if key not in keys:
            continue
        raw = _scalar(data[key], None)
        if raw is None:
            return np.nan
        text = str(raw).strip().lower()
        if text in ("male", "m", "man"):
            return 1.0
        if text in ("female", "f", "woman"):
            return 0.0
        if key == "male" and text in ("0", "1", "0.0", "1.0"):
            return float(float(text) == 1.0)
        code = text.split(".")[0]
        if code in SEX_CODING:
            return float(SEX_CODING[code])
        return np.nan
    return np.nan


def raw_sex_values(root: Path, limit: int = 50) -> dict:
    """Distinct raw values of the sex field in the first files (to read the coding)."""
    seen: dict = {}
    for path in sorted(Path(root).rglob("data_*.npz"))[:limit]:
        with np.load(path, allow_pickle=True) as data:
            for key in SEX_KEYS:
                if key in data.files:
                    v = str(_scalar(data[key], None)); seen[(key, v)] = seen.get((key, v), 0) + 1
                    break
    return seen


def index_harvard_gdp(root: Path, with_hash: bool = True) -> pd.DataFrame:
    files = sorted(Path(root).rglob("data_*.npz"))
    if not files:
        raise FileNotFoundError(f"No data_*.npz files under {root}. Run scripts/01_download_data.py first.")
    records: list[dict[str, Any]] = []
    for path in files:
        with np.load(path, allow_pickle=True) as data:
            keys = set(data.files)
            progression = np.asarray(data["progression"]).reshape(-1) if "progression" in keys else np.array([])
            rec: dict[str, Any] = {
                "sample_id": path.stem,
                "patient_id": path.stem,  # one released map per patient
                "eye_id": path.stem,
                "path": str(path.resolve()),
                "glaucoma": int(_scalar(data["glaucoma"], 0)) if "glaucoma" in keys else np.nan,
                "md": float(_scalar(data["md"])) if "md" in keys else np.nan,
                "age": float(_scalar(data["age"])) if "age" in keys else np.nan,
                "male": _sex_to_male(data, keys),
                "race": str(_scalar(data["race"], "unknown")) if "race" in keys else "unknown",
                "hispanic": str(_scalar(data["hispanic"], "unknown")) if "hispanic" in keys else "unknown",
                "sha256": sha256_file(path) if with_hash else "",
            }
            for i, name in enumerate(PROGRESSION_NAMES):
                value = float(progression[i]) if i < progression.size else np.nan
                rec[name] = value if value in (0.0, 1.0) else np.nan
            records.append(rec)
    return pd.DataFrame(records).drop_duplicates("sample_id").sort_values("sample_id").reset_index(drop=True)


def fill_sex_from_metadata(idx: pd.DataFrame, meta: pd.DataFrame | None) -> pd.DataFrame:
    """Fill missing sex (column 'male': 1 male, 0 female) from the official Harvard-GDP
    metadata table, whose 'gender' column holds the strings 'female'/'male'."""
    if meta is None or "sample_id" not in meta.columns:
        return idx
    col = next((c for c in ("gender", "sex", "male") if c in meta.columns), None)
    if col is None:
        return idx
    def to_male(v):
        t = str(v).strip().lower()
        if t in ("male", "m", "1", "1.0"):
            return 1.0
        if t in ("female", "f", "0", "0.0"):
            return 0.0
        return np.nan
    m = meta[["sample_id", col]].drop_duplicates("sample_id").set_index("sample_id")[col].map(to_male)
    out = idx.copy()
    missing = out["male"].isna() if "male" in out else pd.Series(True, index=out.index)
    out.loc[missing, "male"] = out.loc[missing, "sample_id"].map(m)
    return out


def target_column(task: str) -> str:
    if task == "glaucoma_detection":
        return "glaucoma"
    if task in PROGRESSION_NAMES:
        return task
    raise ValueError(f"Unsupported clinical task: {task}")


def load_hf_metadata(cache_dir: Path | None = None) -> pd.DataFrame | None:
    try:
        from datasets import load_dataset
        ds = load_dataset(HARVARD_GDP_REPO, split="train", cache_dir=str(cache_dir) if cache_dir else None)
        meta = ds.to_pandas()
        if "filename" in meta.columns:
            meta["sample_id"] = meta["filename"].astype(str).str.replace(r"\.npz$", "", regex=True)
        return meta
    except Exception as exc:
        warnings.warn(f"Official metadata unavailable; stratified split will be used ({exc})")
        return None


def stratified_split(df: pd.DataFrame, target_col: str, seed: int) -> pd.DataFrame:
    """70/15/15 stratified split at the patient level (one map per patient)."""
    out = df.copy()
    eligible = out[out[target_col].notna()].copy()
    train, temp = train_test_split(eligible, test_size=0.30, stratify=eligible[target_col], random_state=seed)
    val, test = train_test_split(temp, test_size=0.50, stratify=temp[target_col], random_state=seed)
    mapping = {**{x: "train" for x in train.sample_id}, **{x: "val" for x in val.sample_id}, **{x: "test" for x in test.sample_id}}
    out["split"] = out["sample_id"].map(mapping)
    return out


def assign_splits(df: pd.DataFrame, official: pd.DataFrame | None, target_col: str, seed: int) -> tuple[pd.DataFrame, str]:
    """Use the official split when it yields non-empty train/val/test; otherwise
    fall back to the deterministic stratified split (as in the reported run)."""
    if official is not None and "sample_id" in official.columns:
        col = "glaucoma_detection_use" if target_col == "glaucoma" else "progression_forecasting_use"
        if col in official.columns:
            mapping = {"training": "train", "train": "train", "validation": "val", "valid": "val", "val": "val", "testing": "test", "test": "test"}
            merged = df.merge(official[["sample_id", col]].drop_duplicates("sample_id"), on="sample_id", how="left")
            merged["split"] = merged[col].astype(str).str.lower().map(mapping)
            merged = merged.drop(columns=[col])
            labelled = merged[merged[target_col].notna()]
            if not labelled[labelled.split == "val"].empty and labelled["split"].isna().mean() <= 0.05:
                return merged, "official"
            print("Official split has an empty validation set or unassigned samples; using stratified split.")
    return stratified_split(df, target_col, seed), "stratified_70_15_15"


def validate_split_integrity(df: pd.DataFrame, target_col: str) -> None:
    required = {"sample_id", "patient_id", "path", target_col, "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample IDs.")
    if not df["path"].map(lambda p: Path(p).exists()).all():
        raise FileNotFoundError("At least one indexed path does not exist.")
    if (df.groupby("patient_id")["split"].nunique(dropna=True) > 1).any():
        raise ValueError("Patient leakage across splits.")
    for split in ("train", "val", "test"):
        sub = df[df.split == split]
        if sub.empty or sub[target_col].nunique() < 2:
            raise ValueError(f"Split {split!r} is empty or single-class.")


# --------------------------------------------------------------------------- custom longitudinal data
def load_custom_longitudinal_manifest(csv_path: str | Path, min_visits: int = 3) -> pd.DataFrame:
    """Load a true longitudinal OCT manifest (columns: patient_id, eye_id,
    visit_time, image_path, split; optional label, device, quality_score)."""
    df = pd.read_csv(csv_path)
    required = {"patient_id", "eye_id", "visit_time", "image_path", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing columns: {sorted(missing)}")
    if (df.groupby("patient_id")["split"].nunique() > 1).any():
        raise ValueError("Patient leakage across splits in manifest.")
    parsed = pd.to_datetime(df["visit_time"], errors="coerce")
    df["visit_order"] = parsed if parsed.notna().mean() >= 0.95 else pd.to_numeric(df["visit_time"], errors="coerce")
    df = df.dropna(subset=["visit_order"]).sort_values(["eye_id", "visit_order"])
    counts = df.groupby("eye_id").size()
    df = df[df.eye_id.isin(counts[counts >= min_visits].index)].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"No eye has at least {min_visits} visits.")
    return df


# --------------------------------------------------------------------------- synthetic data (tests only)
def make_synthetic_harvard_like(root: Path, n: int = 60, size: int = 225, seed: int = 0) -> Path:
    """Write ``n`` synthetic RNFLT-like .npz files with the Harvard-GDP keys.

    Used only by the smoke test; these maps carry no clinical meaning.
    """
    rng = np.random.default_rng(seed)
    out = Path(root) / "rnflt_maps"
    out.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[:size, :size]
    r = np.sqrt((yy - size / 2) ** 2 + (xx - size / 2) ** 2) / (size / 2)
    for i in range(n):
        label = i % 2
        thickness = 110 * np.exp(-((r - 0.55) ** 2) / 0.05) * (0.65 if label else 1.0) + rng.normal(0, 6, (size, size))
        np.savez(out / f"data_{i:04d}.npz", rnflt=thickness.astype(np.float32), glaucoma=np.array(label),
                 md=np.array(-2.0 - 4 * label), age=np.array(50 + i % 30), male=np.array(i % 2),
                 race=np.array("synthetic"), hispanic=np.array("unknown"), progression=np.zeros(6))
    return Path(root)
