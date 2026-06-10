"""Download the NIH ChestX-ray14 dataset from Kaggle.

You need a free Kaggle API token (kaggle.json):
  1. Create an account: https://www.kaggle.com
  2. Profile -> Settings -> API -> "Create New Token"  (downloads kaggle.json)
  3. Put kaggle.json at  %USERPROFILE%\\.kaggle\\kaggle.json   (Windows)
     OR set environment variables KAGGLE_USERNAME and KAGGLE_KEY.

Datasets:
  Full (~45 GB):     nih-chest-xrays/data
  Resized 224x224:   you can also use any mirror that keeps Data_Entry_2017.csv;
                     the loader resizes to 224 regardless of source resolution.
"""
from __future__ import annotations

from pathlib import Path

from ..utils import get_logger

logger = get_logger()


def download_dataset(
    dest: str | Path,
    slug: str = "nih-chest-xrays/data",
    unzip: bool = True,
) -> Path:
    """Download a Kaggle dataset to ``dest`` and (optionally) unzip it."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "The 'kaggle' package is not installed. Run: pip install kaggle"
        ) from exc

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    api = KaggleApi()
    api.authenticate()  # raises a clear error if kaggle.json is missing

    logger.info("Downloading %s -> %s (this is large, be patient)...", slug, dest)
    api.dataset_download_files(slug, path=str(dest), unzip=unzip, quiet=False)
    logger.info("Done. Set paths.image_root / paths.metadata_csv in the config to %s", dest)
    return dest
