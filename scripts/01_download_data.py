"""Download the NIH ChestX-ray14 dataset from Kaggle (needs a kaggle.json token)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.download import download_dataset


def main():
    ap = argparse.ArgumentParser(description="Download NIH ChestX-ray14 from Kaggle.")
    ap.add_argument("--dest", default="C:/data/nih-chestxray14", help="download destination folder")
    ap.add_argument("--slug", default="nih-chest-xrays/data", help="Kaggle dataset slug")
    ap.add_argument("--no-unzip", action="store_true", help="keep the downloaded zip(s) zipped")
    args = ap.parse_args()
    download_dataset(args.dest, slug=args.slug, unzip=not args.no_unzip)


if __name__ == "__main__":
    main()
