import numpy as np
import optuna
import pytest

from tabboost.evaluation import StratifiedCVEvaluator
from tabboost.explain import explain, positive_class_values, transformed_frame
from tabboost.models import ModelFactory
from tabboost.pipeline import BalancedReweighting, fit_pipeline
from tabboost.tuning import OptunaTuner, PruningObserver


def test_tuner_returns_params_from_the_search_space(split):
    train, _ = split
    tuner = OptunaTuner(
        StratifiedCVEvaluator(n_splits=3, seed=0), BalancedReweighting(), n_trials=4, seed=0
    )
    result = tuner.tune(ModelFactory.create("lightgbm"), train)
    assert len(result.study.trials) == 4
    assert 100 <= result.best_params["n_estimators"] <= 800
    assert 0.0 < result.best_value <= 1.0
    assert result.best_value == max(t.value for t in result.study.trials if t.value is not None)


def test_unknown_metric_is_rejected():
    with pytest.raises(ValueError):
        OptunaTuner(StratifiedCVEvaluator(), BalancedReweighting(), metric="accuracy")


def test_pruning_observer_reports_running_mean():
    study = optuna.create_study(direction="maximize")
    trial = study.ask()
    observer = PruningObserver(trial, "pr_auc")
    observer.on_fold(0, {"pr_auc": 0.4})
    observer.on_fold(1, {"pr_auc": 0.6})
    assert study.trials[0].intermediate_values == {0: 0.4, 1: pytest.approx(0.5)}


@pytest.mark.parametrize("name", ["lightgbm", "xgboost", "logreg"])
def test_shap_matches_rows_and_features(name, split):
    train, test = split
    strategy = ModelFactory.create(name)
    pipeline = fit_pipeline(strategy, train, strategy.default_params(), BalancedReweighting())
    result = explain(strategy, pipeline, train.X.head(100), test.X)
    assert result.shap_values.shape == result.features.shape
    assert result.features.shape[0] == len(test.y)
    assert set(result.gain.index) == set(result.mean_abs_shap.index)
    assert result.mean_abs_shap.index[0] == "num_signal"


def test_tree_shap_is_additive_for_xgboost(split):
    """SHAP values plus the base value reproduce the model's raw margin."""
    train, test = split
    strategy = ModelFactory.create("xgboost")
    pipeline = fit_pipeline(strategy, train, strategy.default_params(), BalancedReweighting())
    model = pipeline.named_steps["model"]
    rows = transformed_frame(pipeline, test.X).to_numpy()
    explainer = strategy.shap_explainer(model, rows)
    margin = model.predict(rows, output_margin=True)
    reconstructed = explainer.shap_values(rows).sum(axis=1) + explainer.expected_value
    assert np.allclose(reconstructed, margin, atol=1e-3)


@pytest.mark.parametrize("name", ["lightgbm", "logreg"])
def test_shap_is_additive_for_lightgbm_and_linear_models(name, split):
    train, test = split
    strategy = ModelFactory.create(name)
    pipeline = fit_pipeline(strategy, train, strategy.default_params(), BalancedReweighting())
    model = pipeline.named_steps["model"]
    background = transformed_frame(pipeline, train.X).to_numpy()
    rows = transformed_frame(pipeline, test.X).to_numpy()
    explainer = strategy.shap_explainer(model, background)
    values = positive_class_values(explainer.shap_values(rows))
    base = np.ravel(explainer.expected_value)[-1]
    if name == "lightgbm":
        margin = model.predict(rows, raw_score=True)
    else:
        margin = model.decision_function(rows)
    assert np.allclose(values.sum(axis=1) + base, margin, atol=1e-3)


def test_positive_class_values_handles_every_layout():
    rows, features = 5, 2  # two features is the case a shape-only check gets wrong
    class0 = np.zeros((rows, features))
    class1 = np.ones((rows, features))
    assert np.array_equal(positive_class_values([class0, class1]), class1)
    stacked = np.stack([class0, class1], axis=-1)
    assert np.array_equal(positive_class_values(stacked), class1)
    assert np.array_equal(positive_class_values(class1), class1)
