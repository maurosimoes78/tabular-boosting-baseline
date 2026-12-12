"""Preprocessing + model assembled into one scikit-learn ``Pipeline``.

Pipeline pattern: fitting the pipeline fits the preprocessor and the model on
the same rows, in order, and nothing else. The class weight for the positive
class is also derived from the labels the pipeline is fitted on, never from the
full dataset.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from sklearn.pipeline import Pipeline

from tabboost.data import Dataset
from tabboost.models import ModelStrategy, Params
from tabboost.preprocessing import build_preprocessor


class ImbalancePolicy(ABC):
    """Strategy: how much weight the positive class gets, given training labels."""

    name: str

    @abstractmethod
    def positive_weight(self, y_train: np.ndarray) -> float: ...


class NoReweighting(ImbalancePolicy):
    name = "none"

    def positive_weight(self, y_train: np.ndarray) -> float:
        return 1.0


class BalancedReweighting(ImbalancePolicy):
    """Weight = negatives / positives, so both classes carry equal total weight."""

    name = "balanced"

    def positive_weight(self, y_train: np.ndarray) -> float:
        y_train = np.asarray(y_train)
        positives = int((y_train == 1).sum())
        negatives = int((y_train == 0).sum())
        if positives == 0:
            raise ValueError("training labels contain no positive example")
        return negatives / positives


IMBALANCE_POLICIES: dict[str, ImbalancePolicy] = {
    policy.name: policy for policy in (NoReweighting(), BalancedReweighting())
}


def build_pipeline(
    strategy: ModelStrategy,
    data: Dataset,
    params: Params,
    imbalance: ImbalancePolicy,
) -> Pipeline:
    """Unfitted pipeline whose class weight comes from ``data.y`` (the training rows)."""
    preprocessor = build_preprocessor(data.numeric, data.categorical, strategy.scale_numeric)
    model = strategy.build_estimator(params, imbalance.positive_weight(data.y.to_numpy()))
    return Pipeline([("preprocess", preprocessor), ("model", model)])


def fit_pipeline(
    strategy: ModelStrategy,
    train: Dataset,
    params: Params,
    imbalance: ImbalancePolicy,
) -> Pipeline:
    pipeline = build_pipeline(strategy, train, params, imbalance)
    return pipeline.fit(train.X, train.y)
