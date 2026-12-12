"""Static figures for the report (matplotlib, PNG).

Colour follows the model, never its rank: each model family keeps the same
hue in every figure. Grids and axes stay recessive; values are direct-labelled.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import optuna  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID = "#e4e3df"
MODEL_COLORS = {"logreg": "#2a78d6", "lightgbm": "#eb6834", "xgboost": "#1baf7a"}
FALLBACK_COLOR = "#4a3aa7"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_MUTED,
        "axes.titlecolor": TEXT,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "legend.frameon": False,
    }
)


def color_of(model: str) -> str:
    return MODEL_COLORS.get(model, FALLBACK_COLOR)


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_metric_comparison(summary: pd.DataFrame, n_splits: int, path: Path) -> Path:
    """Small multiples, one panel per metric: CV mean with a ±1 std whisker per model.

    ``summary`` has a MultiIndex (model, metric) and columns ``mean``/``std``.
    """
    metrics = [m for m in ("roc_auc", "pr_auc") if m in summary.index.get_level_values(1)]
    models = list(dict.fromkeys(summary.index.get_level_values(0)))
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 3.4))
    for ax, metric in zip(np.atleast_1d(axes), metrics, strict=True):
        means = [summary.loc[(m, metric), "mean"] for m in models]
        stds = [summary.loc[(m, metric), "std"] for m in models]
        y = np.arange(len(models))
        ax.barh(
            y,
            means,
            height=0.55,
            color=[color_of(m) for m in models],
            xerr=stds,
            error_kw={"ecolor": TEXT_MUTED, "elinewidth": 1, "capsize": 3},
        )
        for yi, mean in zip(y, means, strict=True):
            ax.text(mean + 0.01, yi + 0.3, f"{mean:.3f}", va="center", color=TEXT, fontsize=9)
        ax.set_yticks(y, models)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.08)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{metric.replace('_', '-').upper()} ({n_splits}-fold CV)")
    return _save(fig, path)


def plot_curves(predictions: dict[str, tuple[np.ndarray, np.ndarray]], path: Path) -> Path:
    """ROC and precision-recall curves on the hold-out test set, one line per model."""
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(9, 3.8))
    prevalence = None
    for model, (y, proba) in predictions.items():
        fpr, tpr, _ = roc_curve(y, proba)
        precision, recall, _ = precision_recall_curve(y, proba)
        ax_roc.plot(fpr, tpr, color=color_of(model), lw=2, label=model)
        ax_pr.plot(recall, precision, color=color_of(model), lw=2, label=model)
        prevalence = float(np.mean(y))
    ax_roc.plot([0, 1], [0, 1], color=TEXT_MUTED, lw=1, ls="--")
    ax_roc.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (test)")
    if prevalence is not None:
        ax_pr.axhline(prevalence, color=TEXT_MUTED, lw=1, ls="--")
        ax_pr.text(
            0.02, prevalence + 0.02, f"random = {prevalence:.2f}", color=TEXT_MUTED, fontsize=8
        )
    ax_pr.set(xlabel="Recall", ylabel="Precision", title="Precision-recall (test)")
    ax_pr.set_ylim(0, 1.02)
    ax_roc.legend(loc="lower right")
    return _save(fig, path)


def plot_importance(
    importance: pd.Series, title: str, color: str, path: Path, top_k: int = 15
) -> Path:
    top = importance.head(top_k)[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(top) + 1.2))
    ax.barh(top.index, top.to_numpy(), height=0.6, color=color)
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    return _save(fig, path)


def plot_shap_summary(
    shap_values: np.ndarray, features: pd.DataFrame, title: str, path: Path, top_k: int = 15
) -> Path:
    shap.summary_plot(
        shap_values, features, max_display=top_k, show=False, plot_size=(7.0, 0.32 * top_k + 1.5)
    )
    fig = plt.gcf()
    fig.axes[0].set_title(title)
    return _save(fig, path)


def plot_optuna(study: optuna.Study, directory: Path, prefix: str) -> list[Path]:
    """Optimisation history and hyperparameter importance (fANOVA) of one study."""
    from optuna.visualization import matplotlib as ov

    paths = []
    # Optuna switches the global style to ggplot; rc_context restores ours afterwards.
    with warnings.catch_warnings(), plt.rc_context():
        # The matplotlib backend of optuna.visualization is flagged experimental.
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        ax = ov.plot_optimization_history(study)
        ax.set_title(f"{prefix}: optimisation history")
        paths.append(_save(ax.figure, directory / f"{prefix}_optuna_history.png"))
        completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if len(completed) >= 2:
            ax = ov.plot_param_importances(study)
            ax.set_title(f"{prefix}: hyperparameter importance")
            paths.append(_save(ax.figure, directory / f"{prefix}_optuna_param_importance.png"))
    return paths
