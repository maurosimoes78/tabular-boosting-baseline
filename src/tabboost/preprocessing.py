"""Feature preprocessing built as a scikit-learn ``ColumnTransformer``.

Everything that learns from data (imputation values, scaling statistics,
category vocabularies) lives inside the transformer, so it is refitted on the
training fold only whenever the surrounding ``Pipeline`` is fitted. That is the
single mechanism that keeps validation folds free of leakage.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(
    numeric: tuple[str, ...], categorical: tuple[str, ...], scale_numeric: bool
) -> ColumnTransformer:
    """Median-impute (and optionally scale) numerics; mode-impute and one-hot categoricals."""
    numeric_steps: list[tuple[str, object]] = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    categorical_steps = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), list(numeric)),
            ("cat", Pipeline(categorical_steps), list(categorical)),
        ],
        verbose_feature_names_out=False,
    )
