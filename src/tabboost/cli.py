"""Command-line interface.

tabboost compare               # default hyperparameters, all models
tabboost tune --models lightgbm xgboost --trials 40
tabboost run                   # compare + tune + explain + report
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import optuna

from tabboost.data import KNOWN_DATASETS
from tabboost.experiment import Experiment, ExperimentConfig, markdown_summary
from tabboost.metrics import METRICS
from tabboost.models import ModelFactory
from tabboost.pipeline import IMBALANCE_POLICIES

BOOSTERS = ("lightgbm", "xgboost")


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", default="churn", choices=[*KNOWN_DATASETS, "synthetic"])
    common.add_argument(
        "--models", nargs="+", default=ModelFactory.available(), choices=ModelFactory.available()
    )
    common.add_argument("--imbalance", default="balanced", choices=list(IMBALANCE_POLICIES))
    common.add_argument("--folds", type=int, default=5)
    common.add_argument("--test-size", type=float, default=0.2)
    common.add_argument("--trials", type=int, default=40)
    common.add_argument("--metric", default="pr_auc", choices=list(METRICS))
    common.add_argument("--seed", type=int, default=42)
    common.add_argument("--n-jobs", type=int, default=1)
    common.add_argument("--out", type=Path, default=Path("results"))
    common.add_argument(
        "--cache-dir", type=Path, default=None, help="where the OpenML download is cached"
    )

    parser = argparse.ArgumentParser(
        prog="tabboost",
        description="Tabular baseline: logistic regression vs LightGBM vs XGBoost.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("compare", parents=[common], help="CV + test with default parameters")
    sub.add_parser("tune", parents=[common], help="Optuna search, then CV + test")
    sub.add_parser(
        "run", parents=[common], help="compare all, tune and explain the boosters, write the report"
    )
    return parser


def config_from(args: argparse.Namespace) -> ExperimentConfig:
    return ExperimentConfig(
        dataset=args.dataset,
        models=tuple(args.models),
        imbalance=args.imbalance,
        test_size=args.test_size,
        n_splits=args.folds,
        n_trials=args.trials,
        metric=args.metric,
        seed=args.seed,
        n_jobs=args.n_jobs,
        output_dir=args.out,
        cache_dir=args.cache_dir,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    experiment = Experiment(config_from(args))

    explanations = {}
    if args.command in ("compare", "run"):
        experiment.compare()
    if args.command in ("tune", "run"):
        to_tune = [m for m in args.models if args.command == "tune" or m in BOOSTERS]
        for name in to_tune:
            experiment.tune(name)
    if args.command == "run":
        explanations = {m: experiment.explain(m) for m in args.models if m in BOOSTERS}

    report = experiment.write_report(explanations)
    print(markdown_summary(experiment.reports))
    print(f"report written to {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
