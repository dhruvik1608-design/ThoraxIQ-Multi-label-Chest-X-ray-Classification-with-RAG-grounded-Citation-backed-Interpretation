"""Build leakage-safe, patient-wise train/val/test splits from metadata + images."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config
from src.data.splits import make_splits


def main():
    ap = argparse.ArgumentParser(description="Create patient-wise train/val/test splits.")
    ap.add_argument("--config", default=None, help="optional YAML config to override defaults")
    ap.add_argument("--override", "-o", action="append", default=[], help="key=value config override")
    args = ap.parse_args()
    cfg = load_config(args.config, args.override)
    make_splits(cfg)


if __name__ == "__main__":
    main()
