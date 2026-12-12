"""Feature importance for a fitted pipeline: the model's own measure and SHAP.

Gain importance says how much each feature reduced the training loss; mean
|SHAP| says how much each feature moved the predictions on unseen rows. The two
usually agree on the top features and disagree in the tail, which is why both
are reported.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from tabboost.models import ModelStrategy


@dataclass
class Explanation:
    model: str
    gain: pd.Series
    mean_abs_shap: pd.Series
    shap_values: np.ndarray
    features: pd.DataFrame  # transformed rows the SHAP values refer to


def transformed_frame(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    preprocess = pipeline.named_steps["preprocess"]
    names = list(preprocess.get_feature_names_out())
    return pd.DataFrame(preprocess.transform(X), columns=names)


def explain(
    strategy: ModelStrategy,
    pipeline: Pipeline,
    X_background: pd.DataFrame,
    X_explain: pd.DataFrame,
) -> Explanation:
    """Importances of ``pipeline``; SHAP evaluated on ``X_explain`` (normally the test set)."""
    model = pipeline.named_steps["model"]
    background = transformed_frame(pipeline, X_background)
    rows = transformed_frame(pipeline, X_explain)
    names = list(rows.columns)

    explainer = strategy.shap_explainer(model, background.to_numpy())
    with warnings.catch_warnings():
        # SHAP warns that its LightGBM output layout changed; the shape is handled below.
        warnings.simplefilter("ignore", UserWarning)
        values = np.asarray(explainer.shap_values(rows.to_numpy()))
    # Some explainers return one array per class; keep the positive class.
    if values.ndim == 3:
        values = values[..., 1] if values.shape[-1] == 2 else values[1]
    mean_abs = pd.Series(np.abs(values).mean(axis=0), index=names, name=strategy.name)

    return Explanation(
        model=strategy.name,
        gain=strategy.feature_importance(model, names),
        mean_abs_shap=mean_abs.sort_values(ascending=False),
        shap_values=values,
        features=rows,
    )
