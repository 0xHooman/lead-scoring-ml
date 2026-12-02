"""Metrics that answer business questions, not just "what's the AUC"."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def lift_at(y_true: np.ndarray, p: np.ndarray, top: float = 0.1) -> float:
    """If callers only work the top X% of leads by score, how many times more
    conversions do they find than working leads at random?"""
    y_true = np.asarray(y_true)
    k = max(1, int(len(p) * top))
    idx = np.argsort(-np.asarray(p))[:k]
    return float(y_true[idx].mean() / y_true.mean())


def capture_at(y_true: np.ndarray, p: np.ndarray, top: float = 0.2) -> float:
    """Share of all conversions found in the top X% of leads."""
    y_true = np.asarray(y_true)
    k = max(1, int(len(p) * top))
    idx = np.argsort(-np.asarray(p))[:k]
    return float(y_true[idx].sum() / y_true.sum())


def calibration_table(y_true: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    """Predicted vs actual conversion rate per score decile. A calibrated model's
    "30%" leads convert about 30% of the time - which is what lets sales trust it."""
    y_true, p = np.asarray(y_true), np.asarray(p)
    order = np.argsort(p)
    rows = []
    for chunk in np.array_split(order, bins):
        rows.append({
            "predicted": round(float(p[chunk].mean()), 3),
            "actual": round(float(y_true[chunk].mean()), 3),
            "n": int(len(chunk)),
        })
    return rows


def evaluate(y_true: np.ndarray, p: np.ndarray) -> dict:
    return {
        "roc_auc": round(float(roc_auc_score(y_true, p)), 4),
        "pr_auc": round(float(average_precision_score(y_true, p)), 4),
        "brier": round(float(brier_score_loss(y_true, p)), 4),
        "lift_top10": round(lift_at(y_true, p, 0.10), 2),
        "capture_top20": round(capture_at(y_true, p, 0.20), 3),
        "base_rate": round(float(np.mean(y_true)), 4),
    }
