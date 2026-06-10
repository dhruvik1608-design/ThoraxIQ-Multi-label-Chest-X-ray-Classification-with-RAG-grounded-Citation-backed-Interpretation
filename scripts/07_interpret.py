"""End-to-end: predict on one image, then produce a grounded, cited interpretation.

Uses ANTHROPIC_API_KEY if set; otherwise falls back to a deterministic templated
summary built from the retrieved snippets (still grounded and cited).

Example:
    python scripts/07_interpret.py --image C:/data/nih-chestxray14/images_001/images/00000001_000.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config, resolve_path
from src.constants import NUM_LABELS
from src.inference import build_model_from_checkpoint, load_checkpoint, predict_image
from src.rag.interpret import generate_interpretation, render_text
from src.utils import get_device


def main():
    ap = argparse.ArgumentParser(description="Predict + RAG-grounded interpretation for one image.")
    ap.add_argument("--image", required=True, help="path to a chest X-ray image")
    ap.add_argument("--config", default=None)
    ap.add_argument("--override", "-o", action="append", default=[], help="key=value config override")
    ap.add_argument("--checkpoint", default=None, help="path to a .pt checkpoint")
    args = ap.parse_args()
    cfg = load_config(args.config, args.override)

    ckpt_path = args.checkpoint or str(
        resolve_path(cfg.paths.checkpoints_dir) / f"{cfg.model.name}_best.pt"
    )
    device = get_device()
    ckpt = load_checkpoint(ckpt_path, map_location=str(device))
    model = build_model_from_checkpoint(ckpt, device)

    probs = predict_image(model, args.image, cfg.data.image_size, device, cfg.train.amp)
    thresholds = ckpt.get("thresholds")
    thresholds = (
        np.asarray(thresholds, dtype="float32") if thresholds is not None
        else np.full(NUM_LABELS, 0.5, "float32")
    )

    result = generate_interpretation(cfg, probs, thresholds)
    print(render_text(result))


if __name__ == "__main__":
    main()
