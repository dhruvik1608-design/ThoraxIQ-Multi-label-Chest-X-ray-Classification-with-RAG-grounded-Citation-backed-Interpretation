"""Generate a Grad-CAM panel (original + top predicted findings) for one image.

Examples:
    python scripts/05_gradcam.py --image C:/data/nih-chestxray14/images_001/images/00000001_000.png
    python scripts/05_gradcam.py --image x.png --classes Cardiomegaly,Effusion
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config, resolve_path
from src.constants import LABEL_TO_IDX


def _parse_classes(spec: str | None):
    if not spec:
        return None
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if tok.isdigit():
            out.append(int(tok))
        elif tok in LABEL_TO_IDX:
            out.append(LABEL_TO_IDX[tok])
        else:
            raise SystemExit(f"Unknown class '{tok}'. Use a label name or 0-13 index.")
    return out


def main():
    ap = argparse.ArgumentParser(description="Grad-CAM for one chest X-ray.")
    ap.add_argument("--image", required=True, help="path to a chest X-ray image")
    ap.add_argument("--config", default=None)
    ap.add_argument("--override", "-o", action="append", default=[], help="key=value config override")
    ap.add_argument("--checkpoint", default=None, help="path to a .pt checkpoint")
    ap.add_argument("--out", default=None, help="output PNG path")
    ap.add_argument("--classes", default=None, help="comma-separated label names or 0-13 indices")
    ap.add_argument("--top-n", type=int, default=3, help="number of top findings if --classes omitted")
    args = ap.parse_args()
    cfg = load_config(args.config, args.override)

    ckpt = args.checkpoint or str(
        resolve_path(cfg.paths.checkpoints_dir) / f"{cfg.model.name}_best.pt"
    )
    from src.gradcam import run_gradcam

    run_gradcam(
        cfg, ckpt, args.image,
        out_path=args.out,
        class_indices=_parse_classes(args.classes),
        top_n=args.top_n,
    )


if __name__ == "__main__":
    main()
