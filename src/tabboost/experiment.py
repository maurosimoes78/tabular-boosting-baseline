"""Experiment orchestration and the package's composition root.

Facade: ``Experiment`` exposes three steps (compare, tune, explain) and wires
the data source, model factory, imbalance policy, evaluators, tuner and plots
together. The CLI only parses arguments and calls it.

Protocol, fixed for every model so the comparison is fair:
1. one stratified hold-out split (test set) that nothing trains or tunes on;
2. stratified K-fold CV on the training split for the comparison and as the
   Optuna objective;
3. the final pipeline is refitted on the whole training split and scored once
   on the test set.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from tabboost import plots
from tabboost.data import KNOWN_DATASETS, Dataset, DatasetSource, OpenMLSource, SyntheticSource
from tabboost.evaluation import EvaluationResult, HoldoutEvaluator, StratifiedCVEvaluator
from tabboost.explain import Explanation, explain
from tabboost.models import ModelFactory, ModelStrategy, Params
from tabboost.pipeline import IMBALANCE_POLICIES
from tabboost.tuning import OptunaTuner


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: str = "churn"
    models: tuple[str, ...] = ("logreg", "lightgbm", "xgboost")
    imbalance: str = "balanced"
    test_size: float = 0.2
    n_splits: int = 5
    n_trials: int = 40
    metric: str = "pr_auc"
    seed: int = 42
    n_jobs: int = 1
    output_dir: Path = Path("results")
    cache_dir: Path | None = None


def make_source(config: ExperimentConfig) -> DatasetSource:
    """Factory for the dataset source named in the config."""
    if config.dataset == "synthetic":
        return SyntheticSource(seed=config.seed)
    if config.dataset in KNOWN_DATASETS:
        return OpenMLSource(KNOWN_DATASETS[config.dataset], cache_dir=config.cache_dir)
    raise ValueError(f"unknown dataset {config.dataset!r}")


@dataclass
class ModelReport:
    model: str
    params: Params
    cv: dict[str, dict[str, float]]
    test: dict[str, float]
    fit_seconds: float
    tuned: bool = False
    tuning_best_cv: float | None = None
    n_trials: int | None = None
    n_pruned: int | None = None


@dataclass
class Experiment:
    config: ExperimentConfig
    source: DatasetSource | None = None
    reports: list[ModelReport] = field(default_factory=list)

    def __post_init__(self) -> None:
        cfg = self.config
        self.source = self.source or make_source(cfg)
        self.imbalance = IMBALANCE_POLICIES[cfg.imbalance]
        # Optuna selects on ``tuning_cv``; every reported CV score comes from
        # ``report_cv``, a different fold assignment, so a tuned model's CV is not
        # simply the score of its own winning trial.
        self.tuning_cv = StratifiedCVEvaluator(n_splits=cfg.n_splits, seed=cfg.seed)
        self.report_cv = StratifiedCVEvaluator(n_splits=cfg.n_splits, seed=cfg.seed + 1)
        self.out = Path(cfg.output_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        data = self.source.load()
        self.data: Dataset = data
        self.train, self.test = data.train_test_split(cfg.test_size, cfg.seed)
        self._test_predictions: dict[tuple[str, bool], tuple[np.ndarray, np.ndarray]] = {}
        self._fitted: dict[str, tuple[ModelStrategy, object]] = {}

    # -- steps ------------------------------------------------------------

    def strategy(self, name: str) -> ModelStrategy:
        return ModelFactory.create(name, seed=self.config.seed, n_jobs=self.config.n_jobs)

    def evaluate(
        self,
        name: str,
        params: Params | None = None,
        *,
        tuned: bool = False,
        tuning: dict | None = None,
    ) -> ModelReport:
        """CV on the training split, then refit on all of it and score the test set."""
        strategy = self.strategy(name)
        params = dict(params if params is not None else strategy.default_params())
        start = time.perf_counter()
        cv_result = self.report_cv.evaluate(strategy, self.train, params, self.imbalance)
        holdout, stacked = HoldoutEvaluator.stack(self.train, self.test)
        test_result = holdout.evaluate(strategy, stacked, params, self.imbalance)
        elapsed = time.perf_counter() - start
        self._remember(strategy, test_result, tuned)
        report = ModelReport(
            model=name,
            params=params,
            cv=cv_result.summary().to_dict(orient="index"),
            test=test_result.fold_scores[0],
            fit_seconds=round(elapsed, 2),
            tuned=tuned,
            **(tuning or {}),
        )
        self.reports.append(report)
        return report

    def compare(self) -> list[ModelReport]:
        return [self.evaluate(name) for name in self.config.models]

    def tune(self, name: str) -> ModelReport:
        cfg = self.config
        strategy = self.strategy(name)
        tuner = OptunaTuner(
            self.tuning_cv, self.imbalance, metric=cfg.metric, n_trials=cfg.n_trials, seed=cfg.seed
        )
        result = tuner.tune(strategy, self.train)
        plots.plot_optuna(result.study, self.out, name)
        states = [t.state.name for t in result.study.trials]
        return self.evaluate(
            name,
            result.best_params,
            tuned=True,
            tuning={
                "tuning_best_cv": round(result.best_value, 4),
                "n_trials": len(states),
                "n_pruned": states.count("PRUNED"),
            },
        )

    def explain(self, name: str) -> Explanation:
        """Gain and SHAP importance of the most recently fitted ``name`` pipeline."""
        strategy, pipeline = self._fitted[name]
        background = self.train.X.sample(
            n=min(200, len(self.train.y)), random_state=self.config.seed
        )
        explanation = explain(strategy, pipeline, background, self.test.X)
        color = plots.color_of(name)
        plots.plot_importance(
            explanation.gain,
            f"{name}: {_gain_label(name)}",
            color,
            self.out / f"{name}_gain_importance.png",
        )
        plots.plot_importance(
            explanation.mean_abs_shap,
            f"{name}: mean |SHAP| (test set)",
            color,
            self.out / f"{name}_shap_importance.png",
        )
        plots.plot_shap_summary(
            explanation.shap_values,
            explanation.features,
            f"{name}: SHAP values (test set)",
            self.out / f"{name}_shap_summary.png",
        )
        return explanation

    # -- reporting ----------------------------------------------------------

    def write_report(self, explanations: dict[str, Explanation] | None = None) -> Path:
        explanations = explanations or {}
        latest = {r.model: r for r in self.reports if not r.tuned}
        tuned = {r.model: r for r in self.reports if r.tuned}
        if latest:
            plots.plot_metric_comparison(
                _cv_frame(latest.values()), self.config.n_splits, self.out / "cv_comparison.png"
            )
        final = {**latest, **tuned}
        plots.plot_curves(
            {m: self._test_predictions[(m, final[m].tuned)] for m in final},
            self.out / "test_curves.png",
        )
        payload = {
            "dataset": {
                "name": self.data.name,
                "rows": int(len(self.data.y)),
                "features": int(self.data.X.shape[1]),
                "positive_rate": round(self.data.positive_rate, 4),
                "train_rows": int(len(self.train.y)),
                "test_rows": int(len(self.test.y)),
            },
            "config": {
                k: str(v) if isinstance(v, Path) else v for k, v in asdict(self.config).items()
            },
            "reports": [asdict(r) for r in self.reports],
            "top_features": {
                name: {
                    "gain": exp.gain.head(10).round(4).to_dict(),
                    "mean_abs_shap": exp.mean_abs_shap.head(10).round(4).to_dict(),
                }
                for name, exp in explanations.items()
            },
        }
        path = self.out / "metrics.json"
        path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")
        (self.out / "summary.md").write_text(markdown_summary(self.reports), encoding="utf-8")
        return path

    def _remember(
        self, strategy: ModelStrategy, test_result: EvaluationResult, tuned: bool
    ) -> None:
        n_train = len(self.train.y)
        self._fitted[strategy.name] = (strategy, test_result.pipelines[0])
        self._test_predictions[(strategy.name, tuned)] = (
            test_result.y[n_train:],
            test_result.proba[n_train:],
        )


def _gain_label(name: str) -> str:
    return "|coefficient| (standardized)" if name == "logreg" else "total gain"


def _cv_frame(reports) -> pd.DataFrame:
    rows = {
        (r.model, metric): {"mean": stats["mean"], "std": stats["std"]}
        for r in reports
        for metric, stats in r.cv.items()
    }
    return pd.DataFrame.from_dict(rows, orient="index")


def markdown_summary(reports: list[ModelReport]) -> str:
    """Results table ready to paste into the README."""
    lines = [
        "| Model | Params | CV ROC-AUC | CV PR-AUC "
        "| Test ROC-AUC | Test PR-AUC | Test Brier | Time (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in reports:
        cv = r.cv
        lines.append(
            f"| {r.model} | {'tuned' if r.tuned else 'default'} "
            f"| {cv['roc_auc']['mean']:.4f} ± {cv['roc_auc']['std']:.4f} "
            f"| {cv['pr_auc']['mean']:.4f} ± {cv['pr_auc']['std']:.4f} "
            f"| {r.test['roc_auc']:.4f} | {r.test['pr_auc']:.4f} | {r.test['brier']:.4f} "
            f"| {r.fit_seconds:.1f} |"
        )
    return "\n".join(lines) + "\n"
