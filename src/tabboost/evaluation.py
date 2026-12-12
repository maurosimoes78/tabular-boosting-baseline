"""Model evaluation as a Template Method.

``Evaluator.evaluate`` fixes the algorithm: split, fit a fresh pipeline on the
training rows, score the held-out rows, notify observers, aggregate. Subclasses
only decide *how* rows are split (stratified K-fold or a fixed hold-out).

Observer: ``FoldObserver`` instances are told about each finished fold. The
Optuna tuner uses one to report intermediate scores and prune bad trials early.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from tabboost.data import Dataset
from tabboost.metrics import score_all
from tabboost.models import ModelStrategy, Params
from tabboost.pipeline import ImbalancePolicy, fit_pipeline

Split = tuple[np.ndarray, np.ndarray]


class FoldObserver(Protocol):
    """Observer notified after every scored fold."""

    def on_fold(self, fold: int, scores: dict[str, float]) -> None: ...


@dataclass
class EvaluationResult:
    model: str
    fold_scores: list[dict[str, float]]
    # Out-of-fold probabilities, aligned with the evaluated dataset (NaN = never scored).
    proba: np.ndarray
    y: np.ndarray
    pipelines: list[Pipeline] = field(repr=False)

    def summary(self) -> pd.DataFrame:
        """Mean and standard deviation of every metric across folds."""
        frame = pd.DataFrame(self.fold_scores)
        return pd.DataFrame({"mean": frame.mean(), "std": frame.std(ddof=0)})

    def mean(self, metric: str) -> float:
        return float(np.mean([s[metric] for s in self.fold_scores]))


class Evaluator(ABC):
    """Template Method: ``evaluate`` is fixed; ``splits`` is the variable step."""

    def __init__(self, observers: Sequence[FoldObserver] = ()) -> None:
        self._observers = list(observers)

    @abstractmethod
    def splits(self, data: Dataset) -> Iterator[Split]:
        """Positional (train, valid) index pairs."""

    def evaluate(
        self,
        strategy: ModelStrategy,
        data: Dataset,
        params: Params,
        imbalance: ImbalancePolicy,
        observers: Sequence[FoldObserver] = (),
    ) -> EvaluationResult:
        proba = np.full(len(data.y), np.nan)
        fold_scores: list[dict[str, float]] = []
        pipelines: list[Pipeline] = []
        for fold, (train_idx, valid_idx) in enumerate(self.splits(data)):
            if np.intersect1d(train_idx, valid_idx).size:
                raise RuntimeError("train and validation rows overlap")
            train, valid = data.subset(train_idx), data.subset(valid_idx)
            pipeline = fit_pipeline(strategy, train, params, imbalance)
            fold_proba = pipeline.predict_proba(valid.X)[:, 1]
            proba[valid_idx] = fold_proba
            scores = score_all(valid.y.to_numpy(), fold_proba)
            fold_scores.append(scores)
            pipelines.append(pipeline)
            for observer in [*self._observers, *observers]:
                observer.on_fold(fold, scores)
        return EvaluationResult(
            model=strategy.name,
            fold_scores=fold_scores,
            proba=proba,
            y=data.y.to_numpy(),
            pipelines=pipelines,
        )


class StratifiedCVEvaluator(Evaluator):
    """Stratified K-fold: every fold keeps the dataset's positive rate."""

    def __init__(
        self, n_splits: int = 5, seed: int = 0, observers: Sequence[FoldObserver] = ()
    ) -> None:
        super().__init__(observers)
        self._cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    def splits(self, data: Dataset) -> Iterator[Split]:
        yield from self._cv.split(data.X, data.y)


class HoldoutEvaluator(Evaluator):
    """One fixed split: the first ``n_train`` rows train, the rest are scored.

    Built with ``HoldoutEvaluator.stack(train, test)`` so the caller keeps an
    explicit, untouched test set.
    """

    def __init__(self, n_train: int, observers: Sequence[FoldObserver] = ()) -> None:
        super().__init__(observers)
        self._n_train = n_train

    @staticmethod
    def stack(train: Dataset, test: Dataset) -> tuple[HoldoutEvaluator, Dataset]:
        combined = Dataset(
            name=train.name,
            X=pd.concat([train.X, test.X], ignore_index=True),
            y=pd.concat([train.y, test.y], ignore_index=True),
            categorical=train.categorical,
            numeric=train.numeric,
        )
        return HoldoutEvaluator(len(train.y)), combined

    def splits(self, data: Dataset) -> Iterator[Split]:
        n = len(data.y)
        yield np.arange(self._n_train), np.arange(self._n_train, n)
