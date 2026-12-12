"""Model families as interchangeable strategies, created through a factory.

Strategy: ``ModelStrategy`` hides everything that differs between model
families (estimator class, search space, how to read importances, whether
numerics need scaling). Evaluation, tuning and reporting only talk to this
interface, so adding CatBoost later means one new class and one registry line.

Factory: ``ModelFactory`` maps a CLI name to a strategy instance.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np
import optuna
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.base import ClassifierMixin
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

Params = dict[str, Any]


class ModelStrategy(ABC):
    """Strategy interface for one model family."""

    name: str
    # Linear models need standardized inputs; tree ensembles do not.
    scale_numeric: bool = False

    def __init__(self, seed: int = 0, n_jobs: int = 1) -> None:
        self.seed = seed
        self.n_jobs = n_jobs

    @abstractmethod
    def default_params(self) -> Params:
        """Reasonable untuned hyperparameters used for the baseline comparison."""

    @abstractmethod
    def suggest_params(self, trial: optuna.Trial) -> Params:
        """Optuna search space."""

    @abstractmethod
    def build_estimator(self, params: Params, positive_weight: float) -> ClassifierMixin:
        """Estimator configured with ``params``; ``positive_weight`` up-weights class 1."""

    @abstractmethod
    def raw_importance(self, estimator: ClassifierMixin) -> np.ndarray:
        """Per-feature importance in the estimator's own units."""

    def shap_explainer(self, estimator: ClassifierMixin, background: np.ndarray) -> shap.Explainer:
        """Exact, fast TreeExplainer by default; linear models override this."""
        return shap.TreeExplainer(estimator)

    def feature_importance(self, estimator: ClassifierMixin, feature_names: list[str]) -> pd.Series:
        """Importance normalised to sum to 1, sorted descending."""
        values = np.asarray(self.raw_importance(estimator), dtype=float)
        total = values.sum()
        if total > 0:
            values = values / total
        return pd.Series(values, index=feature_names, name=self.name).sort_values(ascending=False)


class LogisticRegressionStrategy(ModelStrategy):
    """Linear baseline; importance is the absolute standardized coefficient."""

    name = "logreg"
    scale_numeric = True

    def default_params(self) -> Params:
        return {"C": 1.0}

    def suggest_params(self, trial: optuna.Trial) -> Params:
        return {"C": trial.suggest_float("C", 1e-3, 1e2, log=True)}

    def build_estimator(self, params: Params, positive_weight: float) -> ClassifierMixin:
        return LogisticRegression(
            **params,
            class_weight={0: 1.0, 1: positive_weight},
            max_iter=5000,
            random_state=self.seed,
        )

    def raw_importance(self, estimator: ClassifierMixin) -> np.ndarray:
        return np.abs(estimator.coef_[0])

    def shap_explainer(self, estimator: ClassifierMixin, background: np.ndarray) -> shap.Explainer:
        return shap.LinearExplainer(estimator, background)


class LightGBMStrategy(ModelStrategy):
    """LightGBM; importance is total split gain."""

    name = "lightgbm"

    def default_params(self) -> Params:
        return {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31}

    def suggest_params(self, trial: optuna.Trial) -> Params:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 8, 128, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }

    def build_estimator(self, params: Params, positive_weight: float) -> ClassifierMixin:
        return LGBMClassifier(
            **params,
            subsample_freq=1,
            scale_pos_weight=positive_weight,
            random_state=self.seed,
            n_jobs=self.n_jobs,
            verbose=-1,
        )

    def raw_importance(self, estimator: ClassifierMixin) -> np.ndarray:
        return estimator.booster_.feature_importance(importance_type="gain")


class XGBoostStrategy(ModelStrategy):
    """XGBoost (hist); importance is total gain."""

    name = "xgboost"

    def default_params(self) -> Params:
        return {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 6}

    def suggest_params(self, trial: optuna.Trial) -> Params:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        }

    def build_estimator(self, params: Params, positive_weight: float) -> ClassifierMixin:
        return XGBClassifier(
            **params,
            tree_method="hist",
            eval_metric="logloss",
            scale_pos_weight=positive_weight,
            random_state=self.seed,
            n_jobs=self.n_jobs,
        )

    def raw_importance(self, estimator: ClassifierMixin) -> np.ndarray:
        scores = estimator.get_booster().get_score(importance_type="total_gain")
        # XGBoost names features f0..fN when trained on arrays and omits unused ones.
        n_features = estimator.n_features_in_
        return np.array([scores.get(f"f{i}", 0.0) for i in range(n_features)])


class ModelFactory:
    """Factory: builds a ``ModelStrategy`` from its registered name."""

    _registry: dict[str, Callable[..., ModelStrategy]] = {
        LogisticRegressionStrategy.name: LogisticRegressionStrategy,
        LightGBMStrategy.name: LightGBMStrategy,
        XGBoostStrategy.name: XGBoostStrategy,
    }

    @classmethod
    def available(cls) -> list[str]:
        return list(cls._registry)

    @classmethod
    def register(cls, name: str, constructor: Callable[..., ModelStrategy]) -> None:
        cls._registry[name] = constructor

    @classmethod
    def create(cls, name: str, seed: int = 0, n_jobs: int = 1) -> ModelStrategy:
        try:
            constructor = cls._registry[name]
        except KeyError as exc:
            raise ValueError(f"unknown model {name!r}; choose from {cls.available()}") from exc
        return constructor(seed=seed, n_jobs=n_jobs)
