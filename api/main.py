"""FastAPI demo for the ChestX-ray14 classifier + RAG-grounded interpretation.

Run from the project root:

    python -m uvicorn api.main:app

Then open http://127.0.0.1:8000/docs in your browser.

Endpoints:
    GET  /health            -> service + model status (works with no model)
    POST /predict           -> 14 probabilities + thresholded flags for an uploaded image
    POST /interpret         -> /predict plus a grounded, cited LLM interpretation

PyTorch is imported lazily, so the server (and /health, /docs) starts even before
torch is installed — only /predict and /interpret need it. Set CHESTXRAY_CHECKPOINT
to point at a specific .pt file; otherwise it looks for checkpoints/<model.name>_best.pt.
"""
from __future__ import annotations

import io
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image

# Make 'src' importable when launched as 'api.main:app' from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
STATIC_DIR = Path(__file__).resolve().parent / "static"

from src.config import load_config, resolve_path  # noqa: E402  (omegaconf only — light)
from src.constants import LABELS, NUM_LABELS  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S"
)
logger = logging.getLogger("api")

DISCLAIMER_FALLBACK = (
    "This is an automated, assistive analysis for research and triage-support only. It is NOT a "
    "medical diagnosis and may be incorrect. All findings must be reviewed and confirmed by a "
    "qualified radiologist or physician."
)
STATE: dict = {}


def _disclaimer() -> str:
    try:
        from src.rag.interpret import DISCLAIMER

        return DISCLAIMER
    except Exception:  # noqa: BLE001 - interpret pulls torch via utils; fall back if absent
        return DISCLAIMER_FALLBACK


def _load_state() -> None:
    cfg = load_config()
    STATE["cfg"] = cfg
    STATE["model"] = None
    STATE["torch_error"] = None

    # --- model (needs torch) -------------------------------------------------
    try:
        from src.inference import build_model_from_checkpoint, load_checkpoint, predict_pil
        from src.utils import get_device

        device = get_device()
        STATE["device"] = device
        STATE["predict_pil"] = predict_pil

        ckpt_path = os.environ.get("CHESTXRAY_CHECKPOINT") or str(
            resolve_path(cfg.paths.checkpoints_dir) / f"{cfg.model.name}_best.pt"
        )
        if Path(ckpt_path).exists():
            ckpt = load_checkpoint(ckpt_path, map_location=str(device))
            STATE["model"] = build_model_from_checkpoint(ckpt, device)
            STATE["model_name"] = ckpt["model_name"]
            STATE["model_metrics"] = ckpt.get("metrics", {}) or {}
            thr = ckpt.get("thresholds")
            STATE["thresholds"] = (
                np.asarray(thr, "float32") if thr is not None else np.full(NUM_LABELS, 0.5, "float32")
            )
            logger.info("Loaded checkpoint: %s", ckpt_path)
        else:
            logger.warning("No checkpoint at %s — /predict returns 503 until you train one.", ckpt_path)
    except ImportError as exc:
        STATE["torch_error"] = str(exc)
        logger.warning(
            "PyTorch not installed (%s). /health and /docs work; /predict and /interpret are "
            "disabled until you run: pip install torch torchvision",
            exc,
        )

    # --- RAG index (optional at startup) ------------------------------------
    try:
        from src.rag.retrieve import Retriever

        STATE["retriever"] = Retriever(cfg)
        logger.info("RAG index loaded.")
    except Exception as exc:  # noqa: BLE001
        STATE["retriever"] = None
        logger.warning("RAG index not loaded (%s). /interpret will retry per request.", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_state()
    yield
    STATE.clear()


app = FastAPI(title="ThoraxIQ — ChestX-ray14 Assistant", version="1.0", lifespan=lifespan)


def _require_model():
    if STATE.get("model") is None:
        if STATE.get("torch_error"):
            raise HTTPException(
                status_code=503,
                detail=("PyTorch is not installed. Run: pip install torch torchvision "
                        f"({STATE['torch_error']})"),
            )
        raise HTTPException(
            status_code=503,
            detail="No model checkpoint loaded. Train a model or set CHESTXRAY_CHECKPOINT.",
        )


async def _read_image(file: UploadFile) -> Image.Image:
    try:
        data = await file.read()
        return Image.open(io.BytesIO(data)).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Could not read image: {exc}") from exc


def _predict(image: Image.Image):
    cfg = STATE["cfg"]
    probs = STATE["predict_pil"](STATE["model"], image, cfg.data.image_size, STATE["device"], cfg.train.amp)
    thresholds = STATE["thresholds"]
    rows = [
        {
            "label": LABELS[i],
            "probability": round(float(probs[i]), 4),
            "threshold": round(float(thresholds[i]), 4),
            "flagged": bool(probs[i] >= thresholds[i]),
        }
        for i in range(NUM_LABELS)
    ]
    rows.sort(key=lambda r: r["probability"], reverse=True)
    return probs, thresholds, rows


@app.get("/", response_class=HTMLResponse)
def root():
    index = STATIC_DIR / "index.html"
    if index.exists():
        return index.read_text(encoding="utf-8")
    return "<h1>ChestX-ray14 Assistant</h1><p>UI file missing — open <a href='/docs'>/docs</a>.</p>"


@app.get("/health")
def health():
    metrics = STATE.get("model_metrics") or {}
    return {
        "status": "ok",
        "torch_installed": STATE.get("torch_error") is None,
        "model_loaded": STATE.get("model") is not None,
        "model_name": STATE.get("model_name"),
        "model_trained": bool(metrics.get("val_mean_auroc")),
        "rag_index_loaded": STATE.get("retriever") is not None,
        "labels": LABELS,
        "disclaimer": _disclaimer(),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    _require_model()
    image = await _read_image(file)
    _, _, rows = _predict(image)
    return {
        "model_name": STATE.get("model_name"),
        "predictions": rows,
        "flagged": [r["label"] for r in rows if r["flagged"]],
        "disclaimer": _disclaimer(),
    }


@app.post("/interpret")
async def interpret(file: UploadFile = File(...)):
    _require_model()
    image = await _read_image(file)
    probs, thresholds, rows = _predict(image)

    retriever = STATE.get("retriever")
    if retriever is None:
        try:
            from src.rag.retrieve import Retriever

            retriever = Retriever(STATE["cfg"])
            STATE["retriever"] = retriever
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=503,
                detail=f"RAG index not available: {exc}. Build it with scripts/06_build_rag.py.",
            ) from exc

    from src.rag.interpret import generate_interpretation, render_text

    result = generate_interpretation(STATE["cfg"], probs, thresholds, retriever)
    return {
        "model_name": STATE.get("model_name"),
        "predictions": rows,
        "interpretation": result,
        "text": render_text(result),
    }
