"""Evaluate a trained checkpoint on the test set and write report artifacts.

Important: decision thresholds are taken from the checkpoint (tuned on the
VALIDATION set during training) or fixed at a constant — never tuned on the test
set, which would leak information and inflate the reported F1.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write figures to files, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from .config import resolve_path
from .constants import LABELS, NUM_LABELS
from .data.dataset import build_dataloaders
from .inference import build_model_from_checkpoint, collect_predictions, load_checkpoint
from .metrics import evaluate_predictions
from .utils import get_device, get_logger

logger = get_logger()


def _resolve_thresholds(cfg, ckpt) -> np.ndarray:
    if cfg.eval.threshold_strategy == "fixed":
        return np.full(NUM_LABELS, float(cfg.eval.fixed_threshold), dtype="float32")
    thr = ckpt.get("thresholds")
    if thr is None:
        logger.warning("No thresholds in checkpoint; falling back to 0.5.")
        return np.full(NUM_LABELS, 0.5, dtype="float32")
    return np.asarray(thr, dtype="float32")


def evaluate(cfg, checkpoint_path: str | Path) -> dict:
    device = get_device()
    ckpt = load_checkpoint(checkpoint_path, map_location=str(device))
    model = build_model_from_checkpoint(ckpt, device)
    logger.info("Loaded %s (epoch %s)", ckpt["model_name"], ckpt.get("epoch"))

    _, _, test_loader = build_dataloaders(cfg)
    y_true, y_prob, ids = collect_predictions(model, test_loader, device, use_amp=cfg.train.amp)

    thresholds = _resolve_thresholds(cfg, ckpt)
    summary, per_label = evaluate_predictions(y_true, y_prob, thresholds)

    out_dir = resolve_path(cfg.paths.reports_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    name = ckpt["model_name"]

    # ---- tables ----------------------------------------------------------
    per_label.to_csv(out_dir / f"{name}_per_label_metrics.csv", index=False)
    (out_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))

    preds_df = pd.DataFrame(y_prob, columns=[f"prob_{l}" for l in LABELS])
    preds_df.insert(0, "Image Index", ids)
    for i, l in enumerate(LABELS):
        preds_df[f"true_{l}"] = y_true[:, i].astype(int)
    preds_df.to_csv(out_dir / f"{name}_test_predictions.csv", index=False)

    # ---- figures ---------------------------------------------------------
    _plot_roc(y_true, y_prob, per_label, fig_dir / f"{name}_roc.png", name)
    _plot_pr(y_true, y_prob, per_label, fig_dir / f"{name}_pr.png", name)
    _plot_auroc_bars(per_label, fig_dir / f"{name}_auroc_bars.png", name)
    history_csv = out_dir / f"{name}_history.csv"
    if history_csv.exists():
        _plot_learning_curves(history_csv, fig_dir / f"{name}_learning_curves.png", name)

    _failure_analysis(ids, y_true, y_prob, thresholds, out_dir / f"{name}_failures.csv")

    logger.info("== %s test results ==", name)
    logger.info("  mean AUROC : %.4f", summary["mean_auroc"])
    logger.info("  mean PR-AUC: %.4f", summary["mean_pr_auc"])
    logger.info("  micro F1   : %.4f | macro F1: %.4f", summary["micro_f1"], summary["macro_f1"])
    logger.info("Artifacts written to %s", out_dir)
    return summary


# --------------------------------------------------------------------------- #
# Plotting helpers                                                             #
# --------------------------------------------------------------------------- #
def _plot_roc(y_true, y_prob, per_label, out, title):
    plt.figure(figsize=(8, 7))
    for i, label in enumerate(LABELS):
        if y_true[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_true[:, i], y_prob[:, i])
        plt.plot(fpr, tpr, lw=1, label=f"{label} ({per_label.auroc[i]:.2f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(f"ROC curves — {title} (mean AUROC {np.nanmean(per_label.auroc):.3f})")
    plt.legend(fontsize=6, loc="lower right")
    plt.tight_layout()
    plt.savefig(out, dpi=130)
    plt.close()


def _plot_pr(y_true, y_prob, per_label, out, title):
    plt.figure(figsize=(8, 7))
    for i, label in enumerate(LABELS):
        if y_true[:, i].sum() == 0:
            continue
        prec, rec, _ = precision_recall_curve(y_true[:, i], y_prob[:, i])
        plt.plot(rec, prec, lw=1, label=f"{label} ({per_label.pr_auc[i]:.2f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall — {title} (mean PR-AUC {np.nanmean(per_label.pr_auc):.3f})")
    plt.legend(fontsize=6, loc="upper right")
    plt.tight_layout()
    plt.savefig(out, dpi=130)
    plt.close()


def _plot_auroc_bars(per_label, out, title):
    order = per_label.sort_values("auroc")
    plt.figure(figsize=(8, 5))
    plt.barh(order.label, order.auroc, color="#3b7dd8")
    plt.axvline(0.5, color="k", ls="--", lw=0.8)
    plt.xlabel("AUROC")
    plt.title(f"Per-label AUROC — {title}")
    plt.tight_layout()
    plt.savefig(out, dpi=130)
    plt.close()


def _plot_learning_curves(history_csv, out, title):
    h = pd.read_csv(history_csv)
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(h.epoch, h.train_loss, "o-", color="tab:red", label="train loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("train loss", color="tab:red")
    ax2 = ax1.twinx()
    ax2.plot(h.epoch, h.val_mean_auroc, "s-", color="tab:blue", label="val mAUROC")
    ax2.set_ylabel("val mean AUROC", color="tab:blue")
    plt.title(f"Learning curves — {title}")
    fig.tight_layout()
    plt.savefig(out, dpi=130)
    plt.close()


def _failure_analysis(ids, y_true, y_prob, thresholds, out, top_k: int = 40):
    """Most confident mistakes (high-probability false positives / negatives)."""
    rows = []
    y_pred = (y_prob >= thresholds).astype(int)
    for i, label in enumerate(LABELS):
        wrong = np.where(y_pred[:, i] != y_true[:, i])[0]
        for j in wrong:
            kind = "false_positive" if y_pred[j, i] == 1 else "false_negative"
            confidence = abs(y_prob[j, i] - thresholds[i])
            rows.append({
                "Image Index": ids[j],
                "label": label,
                "type": kind,
                "prob": float(y_prob[j, i]),
                "threshold": float(thresholds[i]),
                "confidence": float(confidence),
            })
    df = pd.DataFrame(rows).sort_values("confidence", ascending=False).head(top_k)
    df.to_csv(out, index=False)
