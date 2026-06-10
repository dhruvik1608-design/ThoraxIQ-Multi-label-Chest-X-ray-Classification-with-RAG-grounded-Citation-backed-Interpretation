"""Train a model (resnet18 | vgg19 | custom_cnn).

Examples:
    python scripts/03_train.py
    python scripts/03_train.py -o model.name=vgg19 -o train.epochs=10
    python scripts/03_train.py -o model.name=custom_cnn -o loss.type=focal
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config


def main():
    ap = argparse.ArgumentParser(description="Train a ChestX-ray14 classifier.")
    ap.add_argument("--config", default=None, help="optional YAML config to override defaults")
    ap.add_argument("--override", "-o", action="append", default=[], help="key=value config override")
    args = ap.parse_args()
    cfg = load_config(args.config, args.override)

    from src.train import train  # imported here so --help is fast

    train(cfg)


if __name__ == "__main__":
    main()
