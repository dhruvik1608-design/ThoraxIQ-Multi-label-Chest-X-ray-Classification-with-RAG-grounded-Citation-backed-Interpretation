"""Build leakage-safe, patient-wise train/val/test splits.

The key rule for ChestX-ray14: a single patient may have many studies. If images
from the same patient land in both train and test, the model can "memorize" the
patient and the test score is inflated (data leakage). We therefore split by
``Patient ID`` so every patient appears in exactly one split.

Outputs (written to ``paths.splits_dir``):
  image_index.csv  -- Image Index -> absolute file path (cached scan of disk)
  train.csv / val.csv / test.csv  -- per-split rows with 14 multi-hot label cols
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from ..config import resolve_path
from ..constants import LABELS, NO_FINDING
from ..utils import get_logger

logger = get_logger()


def build_image_index(image_root: str | Path, cache_csv: str | Path) -> pd.DataFrame:
    """Scan ``image_root`` recursively for PNGs, returning Image Index -> path.

    Cached to ``cache_csv`` so the (slow) directory scan runs only once.
    """
    cache_csv = resolve_path(str(cache_csv))
    if cache_csv.exists():
        logger.info("Using cached image index: %s", cache_csv)
        return pd.read_csv(cache_csv)

    image_root = Path(image_root)
    if not image_root.exists():
        raise FileNotFoundError(
            f"image_root does not exist: {image_root}. "
            "Download the data first (scripts/01_download_data.py) and set paths.image_root."
        )

    logger.info("Scanning %s for PNG images (one time)...", image_root)
    rows = [{"Image Index": p.name, "path": str(p)} for p in image_root.rglob("*.png")]
    if not rows:
        raise FileNotFoundError(f"No .png images found under {image_root}")

    df = pd.DataFrame(rows).drop_duplicates("Image Index")
    cache_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_csv, index=False)
    logger.info("Indexed %d images -> %s", len(df), cache_csv)
    return df


def load_metadata(metadata_csv: str | Path) -> pd.DataFrame:
    """Load Data_Entry_2017.csv and add a 0/1 column per finding (multi-hot)."""
    metadata_csv = Path(metadata_csv)
    if not metadata_csv.exists():
        raise FileNotFoundError(
            f"metadata_csv not found: {metadata_csv}. Set paths.metadata_csv in the config."
        )
    df = pd.read_csv(metadata_csv)

    finding_sets = df["Finding Labels"].str.split("|").apply(set)
    for label in LABELS:
        df[label] = finding_sets.apply(lambda s, lab=label: int(lab in s))
    df["No Finding"] = finding_sets.apply(lambda s: int(NO_FINDING in s))
    return df


def _three_way_group_split(
    df: pd.DataFrame, group_col: str, val_frac: float, test_frac: float, seed: int
):
    """Split rows into train/val/test keeping each group in one split."""
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_frac, random_state=seed)
    trainval_idx, test_idx = next(gss_test.split(df, groups=df[group_col]))
    df_trainval = df.iloc[trainval_idx].reset_index(drop=True)
    df_test = df.iloc[test_idx].reset_index(drop=True)

    # val fraction expressed relative to the remaining (train+val) rows
    val_rel = val_frac / (1.0 - test_frac)
    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_rel, random_state=seed)
    train_idx, val_idx = next(gss_val.split(df_trainval, groups=df_trainval[group_col]))
    return (
        df_trainval.iloc[train_idx].reset_index(drop=True),
        df_trainval.iloc[val_idx].reset_index(drop=True),
        df_test,
    )


def make_splits(cfg) -> dict[str, pd.DataFrame]:
    """Create train/val/test CSVs from metadata + on-disk images."""
    splits_dir = resolve_path(cfg.paths.splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)

    index_df = build_image_index(cfg.paths.image_root, cfg.paths.image_index_csv)
    meta_df = load_metadata(cfg.paths.metadata_csv)

    df = meta_df.merge(index_df, on="Image Index", how="inner")
    missing = len(meta_df) - len(df)
    if missing:
        logger.warning("%d metadata rows had no matching image file (skipped).", missing)
    if df.empty:
        raise RuntimeError(
            "No rows after joining metadata with images. Check paths.image_root and metadata_csv."
        )

    if cfg.data.use_official_split:
        train_df, val_df, test_df = _official_split(df, cfg)
    else:
        train_df, val_df, test_df = _three_way_group_split(
            df, "Patient ID", cfg.data.val_fraction, cfg.data.test_fraction, cfg.seed
        )

    _assert_no_patient_overlap(train_df, val_df, test_df)

    keep = ["Image Index", "path", "Patient ID", "Finding Labels", *LABELS]
    out = {}
    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        part = part[keep]
        part.to_csv(splits_dir / f"{name}.csv", index=False)
        out[name] = part
        logger.info(
            "%-5s: %6d images | %5d patients | positives/label avg %.1f",
            name, len(part), part["Patient ID"].nunique(), part[LABELS].sum().mean(),
        )
    return out


def _official_split(df: pd.DataFrame, cfg):
    """Use NIH's published train_val_list.txt / test_list.txt if available."""
    root = Path(cfg.paths.image_root)
    tv_list = next(root.rglob("train_val_list.txt"), None)
    test_list = next(root.rglob("test_list.txt"), None)
    if tv_list is None or test_list is None:
        raise FileNotFoundError(
            "use_official_split=true but train_val_list.txt / test_list.txt not found "
            f"under {root}."
        )
    tv_names = set(tv_list.read_text().split())
    test_names = set(test_list.read_text().split())
    df_tv = df[df["Image Index"].isin(tv_names)].reset_index(drop=True)
    df_test = df[df["Image Index"].isin(test_names)].reset_index(drop=True)

    # carve a patient-wise val set out of the official train_val list
    val_rel = cfg.data.val_fraction / (1.0 - cfg.data.test_fraction)
    gss = GroupShuffleSplit(n_splits=1, test_size=val_rel, random_state=cfg.seed)
    tr_idx, val_idx = next(gss.split(df_tv, groups=df_tv["Patient ID"]))
    return (
        df_tv.iloc[tr_idx].reset_index(drop=True),
        df_tv.iloc[val_idx].reset_index(drop=True),
        df_test,
    )


def _assert_no_patient_overlap(train_df, val_df, test_df) -> None:
    tr, va, te = (set(d["Patient ID"]) for d in (train_df, val_df, test_df))
    assert not (tr & va), "Patient leakage between train and val!"
    assert not (tr & te), "Patient leakage between train and test!"
    assert not (va & te), "Patient leakage between val and test!"
    logger.info("Leakage check passed: no shared patients across splits.")
