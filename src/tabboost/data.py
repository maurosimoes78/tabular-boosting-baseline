"""Dataset loading.

``DatasetSource`` is a Strategy: the rest of the package only sees a ``Dataset``
and never knows whether rows came from OpenML or from a synthetic generator.
``OpenMLSource`` is also an Adapter around ``sklearn.datasets.fetch_openml``,
turning an ARFF payload into a clean, typed ``DataFrame``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class Dataset:
    """Features, binary target (1 = positive class) and the column roles."""

    name: str
    X: pd.DataFrame
    y: pd.Series
    categorical: tuple[str, ...]
    numeric: tuple[str, ...]

    @property
    def positive_rate(self) -> float:
        return float(self.y.mean())

    def subset(self, index: np.ndarray) -> Dataset:
        """Rows selected by position, keeping the column roles."""
        return Dataset(
            name=self.name,
            X=self.X.iloc[index].reset_index(drop=True),
            y=self.y.iloc[index].reset_index(drop=True),
            categorical=self.categorical,
            numeric=self.numeric,
        )

    def train_test_split(self, test_size: float, seed: int) -> tuple[Dataset, Dataset]:
        """Stratified hold-out split; the test part is never seen during CV or tuning."""
        idx = np.arange(len(self.y))
        train_idx, test_idx = train_test_split(
            idx, test_size=test_size, stratify=self.y, random_state=seed
        )
        return self.subset(train_idx), self.subset(test_idx)


class DatasetSource(ABC):
    """Strategy: where a ``Dataset`` comes from."""

    @abstractmethod
    def load(self) -> Dataset: ...


@dataclass(frozen=True)
class OpenMLSpec:
    """How to read one OpenML dataset: id, positive label and column roles."""

    name: str
    data_id: int
    positive_label: str
    categorical: tuple[str, ...]
    drop: tuple[str, ...] = field(default_factory=tuple)


# Telecom customer churn (OpenML 40701): 5,000 customers, ~14% churners.
# ``phone_number`` is an identifier, not a feature, so it is dropped.
CHURN = OpenMLSpec(
    name="churn",
    data_id=40701,
    positive_label="1",
    categorical=("state", "area_code", "international_plan", "voice_mail_plan"),
    drop=("phone_number",),
)

KNOWN_DATASETS: dict[str, OpenMLSpec] = {CHURN.name: CHURN}


class OpenMLSource(DatasetSource):
    """Adapter: OpenML ARFF download -> ``Dataset`` with explicit column roles."""

    def __init__(self, spec: OpenMLSpec, cache_dir: str | Path | None = None) -> None:
        self._spec = spec
        self._cache_dir = str(cache_dir) if cache_dir is not None else None

    def load(self) -> Dataset:
        spec = self._spec
        # The pandas ARFF parser chokes on numeric nominal values in this file,
        # so the pure-python parser is used; it is fast enough for small data.
        bunch = fetch_openml(
            data_id=spec.data_id,
            as_frame=True,
            data_home=self._cache_dir,
            parser="liac-arff",
        )
        X = bunch.data.drop(columns=list(spec.drop))
        y = (bunch.target.astype(str) == spec.positive_label).astype(int).rename("target")
        return _typed_dataset(spec.name, X, y, spec.categorical)


class SyntheticSource(DatasetSource):
    """Offline imbalanced dataset with numeric and categorical columns (tests, demos)."""

    def __init__(self, n_samples: int = 600, positive_rate: float = 0.15, seed: int = 0) -> None:
        self._n = n_samples
        self._rate = positive_rate
        self._seed = seed

    def load(self) -> Dataset:
        rng = np.random.default_rng(self._seed)
        n = self._n
        X = pd.DataFrame(
            {
                "num_signal": rng.normal(size=n),
                "num_noise": rng.normal(size=n),
                "num_skewed": rng.exponential(size=n),
                "cat_signal": rng.choice(["a", "b", "c"], size=n),
                "cat_noise": rng.choice(["x", "y"], size=n),
            }
        )
        logit = 2.0 * X["num_signal"] + 1.5 * (X["cat_signal"] == "a") + 0.5 * X["num_skewed"]
        threshold = np.quantile(logit + rng.normal(scale=0.5, size=n), 1.0 - self._rate)
        y = (logit + rng.normal(scale=0.5, size=n) > threshold).astype(int).rename("target")
        # A few missing values so the imputers are exercised.
        X.loc[rng.choice(n, size=n // 50, replace=False), "num_noise"] = np.nan
        return _typed_dataset("synthetic", X, y, ("cat_signal", "cat_noise"))


def _typed_dataset(
    name: str, X: pd.DataFrame, y: pd.Series, categorical: tuple[str, ...]
) -> Dataset:
    """Categoricals as strings, everything else as float; roles recorded explicitly."""
    X = X.copy()
    numeric = tuple(c for c in X.columns if c not in categorical)
    for col in categorical:
        X[col] = X[col].map(lambda v: str(v) if pd.notna(v) else np.nan).astype(object)
    for col in numeric:
        X[col] = pd.to_numeric(X[col].astype(str), errors="coerce").astype(float)
    return Dataset(
        name=name,
        X=X.reset_index(drop=True),
        y=y.reset_index(drop=True),
        categorical=categorical,
        numeric=numeric,
    )
