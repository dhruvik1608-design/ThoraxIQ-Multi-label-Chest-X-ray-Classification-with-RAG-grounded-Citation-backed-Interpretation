"""Evaluate a trained checkpoint on the test set and write report artifacts.

Examples:
    python scripts/04_evaluate.py
    python scripts/04_evaluate.py -o model.name=vgg19
    python scripts/04_evaluate.py --checkpoint checkpoints/resnet18_best.pt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config, resolve_path


def main():
    ap = argparse.ArgumentParser(description="Evaluate a checkpoint on the test set.")
    ap.add_argument("--config", default=None)
    ap.add_argument("--override", "-o", action="append", default=[], help="key=value config override")
    ap.add_argument("--checkpoint", default=None, help="path to a .pt checkpoint")
    args = ap.parse_args()
    cfg = load_config(args.config, args.override)

    ckpt = args.checkpoint or str(
        resolve_path(cfg.paths.checkpoints_dir) / f"{cfg.model.name}_best.pt"
    )
    from src.evaluate import evaluate

    evaluate(cfg, ckpt)


if __name__ == "__main__":
    main()
