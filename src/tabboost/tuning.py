"""Hyperparameter search with Optuna.

Each trial is scored by the same ``Evaluator`` used for the baseline
comparison, on the training split only; the hold-out test set is never
touched. A ``FoldObserver`` reports the running mean after each fold so the
median pruner can stop unpromising trials early.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import optuna

from tabboost.data import Dataset
from tabboost.evaluation import Evaluator
from tabboost.metrics import HIGHER_IS_BETTER
from tabboost.models import ModelStrategy, Params
from tabboost.pipeline import ImbalancePolicy


class PruningObserver:
    """Observer: forwards the running fold mean to Optuna and prunes if asked."""

    def __init__(self, trial: optuna.Trial, metric: str) -> None:
        self._trial = trial
        self._metric = metric
        self._values: list[float] = []

    def on_fold(self, fold: int, scores: dict[str, float]) -> None:
        self._values.append(scores[self._metric])
        self._trial.report(float(np.mean(self._values)), step=fold)
        if self._trial.should_prune():
            raise optuna.TrialPruned()


@dataclass
class TuningResult:
    study: optuna.Study
    best_params: Params
    best_value: float


class OptunaTuner:
    """Searches ``strategy``'s space, maximising (or minimising) one CV metric."""

    def __init__(
        self,
        evaluator: Evaluator,
        imbalance: ImbalancePolicy,
        metric: str = "pr_auc",
        n_trials: int = 50,
        seed: int = 0,
        timeout: float | None = None,
    ) -> None:
        if metric not in HIGHER_IS_BETTER:
            raise ValueError(f"unknown metric {metric!r}")
        self._evaluator = evaluator
        self._imbalance = imbalance
        self._metric = metric
        self._n_trials = n_trials
        self._seed = seed
        self._timeout = timeout

    def tune(self, strategy: ModelStrategy, train: Dataset) -> TuningResult:
        study = optuna.create_study(
            study_name=f"{strategy.name}-{self._metric}",
            direction="maximize" if HIGHER_IS_BETTER[self._metric] else "minimize",
            sampler=optuna.samplers.TPESampler(seed=self._seed),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
        )

        def objective(trial: optuna.Trial) -> float:
            params = strategy.suggest_params(trial)
            result = self._evaluator.evaluate(
                strategy,
                train,
                params,
                self._imbalance,
                observers=[PruningObserver(trial, self._metric)],
            )
            return result.mean(self._metric)

        study.optimize(objective, n_trials=self._n_trials, timeout=self._timeout)
        # Optuna stores the suggested values; rebuild the full parameter dict from them.
        best_params = strategy.suggest_params(optuna.trial.FixedTrial(study.best_params))
        return TuningResult(study=study, best_params=best_params, best_value=study.best_value)
