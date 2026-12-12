"""Threshold-free metrics for imbalanced binary classification.

ROC-AUC measures ranking quality regardless of prevalence. PR-AUC (average
precision) is the more honest headline when positives are rare: a random
ranker scores the positive rate, not 0.5. The Brier score checks calibration,
which class reweighting deliberately distorts.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

MetricFn = Callable[[np.ndarray, np.ndarray], float]

METRICS: dict[str, MetricFn] = {
    "roc_auc": roc_auc_score,
    "pr_auc": average_precision_score,
    "brier": brier_score_loss,
}

# Direction used by the tuner: True when larger is better.
HIGHER_IS_BETTER: dict[str, bool] = {"roc_auc": True, "pr_auc": True, "brier": False}


def score_all(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    """Every registered metric on one set of predicted positive-class probabilities."""
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    if y_true.shape != proba.shape:
        raise ValueError(f"shape mismatch: y {y_true.shape} vs proba {proba.shape}")
    if len(np.unique(y_true)) < 2:
        raise ValueError("metrics need both classes in y_true")
    return {name: float(fn(y_true, proba)) for name, fn in METRICS.items()}
