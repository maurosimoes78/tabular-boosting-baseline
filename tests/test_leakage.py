"""Guards against the usual ways a tabular validation score gets inflated."""

import numpy as np
import pandas as pd
import pytest

from tabboost.data import Dataset, SyntheticSource
from tabboost.evaluation import HoldoutEvaluator, StratifiedCVEvaluator
from tabboost.experiment import Experiment, ExperimentConfig
from tabboost.models import ModelFactory
from tabboost.pipeline import BalancedReweighting, NoReweighting


def test_folds_are_disjoint_stratified_and_cover_every_row(dataset):
    evaluator = StratifiedCVEvaluator(n_splits=5, seed=0)
    seen = []
    for train_idx, valid_idx in evaluator.splits(dataset):
        assert np.intersect1d(train_idx, valid_idx).size == 0
        rate = dataset.y.iloc[valid_idx].mean()
        assert rate == pytest.approx(dataset.positive_rate, abs=0.02)
        seen.append(valid_idx)
    assert np.array_equal(np.sort(np.concatenate(seen)), np.arange(len(dataset.y)))


def test_preprocessing_statistics_come_from_the_training_fold_only(dataset):
    evaluator = StratifiedCVEvaluator(n_splits=4, seed=0)
    strategy = ModelFactory.create("logreg")
    result = evaluator.evaluate(strategy, dataset, strategy.default_params(), NoReweighting())
    for pipeline, (train_idx, _) in zip(result.pipelines, evaluator.splits(dataset), strict=True):
        numeric = pipeline.named_steps["preprocess"].named_transformers_["num"]
        train_rows = dataset.X.iloc[train_idx][list(dataset.numeric)]
        all_rows = dataset.X[list(dataset.numeric)]
        medians = train_rows.median().to_numpy()
        assert np.allclose(numeric.named_steps["impute"].statistics_, medians)
        imputed = train_rows.fillna(train_rows.median())
        scaler_mean = numeric.named_steps["scale"].mean_
        assert np.allclose(scaler_mean, imputed.mean().to_numpy())
        # Sanity: the full-data mean differs, so the check above can actually fail.
        assert not np.allclose(scaler_mean, all_rows.fillna(all_rows.median()).mean())


def test_class_weight_is_computed_per_training_fold(dataset):
    evaluator = StratifiedCVEvaluator(n_splits=3, seed=1)
    strategy = ModelFactory.create("xgboost")
    params = {"n_estimators": 20, "max_depth": 2}
    result = evaluator.evaluate(strategy, dataset, params, BalancedReweighting())
    full_ratio = (dataset.y == 0).sum() / (dataset.y == 1).sum()
    for pipeline, (train_idx, _) in zip(result.pipelines, evaluator.splits(dataset), strict=True):
        y_train = dataset.y.iloc[train_idx]
        expected = (y_train == 0).sum() / (y_train == 1).sum()
        # Otherwise the check below could not tell fold-local from global weights.
        assert expected != pytest.approx(full_ratio, rel=1e-6)
        assert pipeline.named_steps["model"].get_params()["scale_pos_weight"] == pytest.approx(
            expected
        )


def test_categories_unseen_in_training_fold_are_not_encoded(dataset):
    X = dataset.X.copy()
    X.loc[:9, "cat_noise"] = "only-in-test"
    data = Dataset(dataset.name, X, dataset.y, dataset.categorical, dataset.numeric)
    n_train = len(data.y) - 10
    order = np.r_[10 : len(data.y), 0:10]  # the 10 marked rows end up in the test part
    reordered = data.subset(order)
    holdout = HoldoutEvaluator(n_train)
    strategy = ModelFactory.create("lightgbm")
    result = holdout.evaluate(strategy, reordered, {"n_estimators": 20}, NoReweighting())
    names = result.pipelines[0].named_steps["preprocess"].get_feature_names_out()
    assert not any("only-in-test" in n for n in names)


def test_shuffled_labels_score_like_chance(dataset):
    """If the features leaked the target, a shuffled target would still look predictable."""
    rng = np.random.default_rng(0)
    shuffled = Dataset(
        dataset.name,
        dataset.X,
        pd.Series(rng.permutation(dataset.y.to_numpy()), name="target"),
        dataset.categorical,
        dataset.numeric,
    )
    strategy = ModelFactory.create("lightgbm")
    result = StratifiedCVEvaluator(n_splits=5, seed=0).evaluate(
        strategy, shuffled, {"n_estimators": 50}, BalancedReweighting()
    )
    assert result.mean("roc_auc") == pytest.approx(0.5, abs=0.08)
    assert result.mean("pr_auc") < dataset.positive_rate + 0.08


def test_tuning_never_sees_the_test_set(tmp_path):
    """Drive the real experiment and record every row the tuner evaluates."""
    config = ExperimentConfig(
        dataset="synthetic", models=("logreg",), n_splits=3, n_trials=3, output_dir=tmp_path
    )
    experiment = Experiment(config, source=SyntheticSource(n_samples=400, seed=3))
    test_rows = experiment.test.X
    seen: list[int] = []

    class RecordingEvaluator(StratifiedCVEvaluator):
        def evaluate(self, strategy, data, params, imbalance, observers=()):
            seen.append(len(data.y))
            assert data.X.merge(test_rows, how="inner").empty
            return super().evaluate(strategy, data, params, imbalance, observers)

    experiment.tuning_cv = RecordingEvaluator(n_splits=3, seed=0)
    experiment.tune("logreg")
    assert len(seen) == 3
    assert set(seen) == {len(experiment.train.y)}


def test_holdout_trains_on_train_rows_and_scores_test_rows(split):
    train, test = split
    evaluator, stacked = HoldoutEvaluator.stack(train, test)
    ((train_idx, test_idx),) = list(evaluator.splits(stacked))
    assert np.array_equal(train_idx, np.arange(len(train.y)))
    assert np.array_equal(test_idx, np.arange(len(train.y), len(stacked.y)))
