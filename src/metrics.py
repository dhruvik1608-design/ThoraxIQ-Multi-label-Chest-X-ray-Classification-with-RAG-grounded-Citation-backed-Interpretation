"""Evaluation metrics for multi-label classification.

Primary metric (per the brief): mean AUROC across the 14 labels.
Secondary: per-label AUROC, PR-AUC (average precision), and thresholded
micro/macro F1, precision and recall.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .constants import LABELS

_EPS = 1e-8


def _column_defined(y_col: np.ndarray) -> bool:
    """A ranking metric needs at least one positive and one negative."""
    s = y_col.sum()
    return 0 < s < len(y_col)


def per_label_auroc(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    out = np.full(y_true.shape[1], np.nan)
    for c in range(y_true.shape[1]):
        if _column_defined(y_true[:, c]):
            out[c] = roc_auc_score(y_true[:, c], y_prob[:, c])
    return out


def per_label_pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> np.ndarray:
    out = np.full(y_true.shape[1], np.nan)
    for c in range(y_true.shape[1]):
        if y_true[:, c].sum() > 0:
            out[c] = average_precision_score(y_true[:, c], y_prob[:, c])
    return out


def find_best_thresholds(
    y_true: np.ndarray, y_prob: np.ndarray, default: float = 0.5
) -> np.ndarray:
    """Per-label decision threshold that maximizes F1 (tuned on validation)."""
    thresholds = np.full(y_true.shape[1], default, dtype="float32")
    for c in range(y_true.shape[1]):
        if y_true[:, c].sum() == 0:
            continue
        prec, rec, thr = precision_recall_curve(y_true[:, c], y_prob[:, c])
        f1 = 2 * prec * rec / (prec + rec + _EPS)
        # thr has length len(prec) - 1; align by dropping the last prec/rec point
        best = int(np.nanargmax(f1[:-1])) if len(thr) else 0
        if len(thr):
            thresholds[c] = thr[best]
    return thresholds


def thresholded_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray
) -> dict:
    """Micro/macro F1, precision, recall at the given per-label thresholds."""
    y_pred = (y_prob >= thresholds).astype(int)
    return {
        "micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "micro_precision": precision_score(y_true, y_pred, average="micro", zero_division=0),
        "micro_recall": recall_score(y_true, y_pred, average="micro", zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }


def evaluate_predictions(
    y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray | None = None
) -> tuple[dict, pd.DataFrame]:
    """Full evaluation. Returns (summary_dict, per_label_dataframe)."""
    auroc = per_label_auroc(y_true, y_prob)
    pr_auc = per_label_pr_auc(y_true, y_prob)

    if thresholds is None:
        thresholds = find_best_thresholds(y_true, y_prob)
    thr_metrics = thresholded_metrics(y_true, y_prob, thresholds)

    per_label = pd.DataFrame({
        "label": LABELS,
        "positives": y_true.sum(axis=0).astype(int),
        "auroc": auroc,
        "pr_auc": pr_auc,
        "threshold": thresholds,
    })

    summary = {
        "mean_auroc": float(np.nanmean(auroc)),
        "mean_pr_auc": float(np.nanmean(pr_auc)),
        **{k: float(v) for k, v in thr_metrics.items()},
    }
    return summary, per_label
