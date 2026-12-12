import numpy as np
import optuna
import pytest

from tabboost.models import ModelFactory
from tabboost.pipeline import BalancedReweighting, fit_pipeline

MODELS = ModelFactory.available()


def test_factory_knows_the_three_families():
    assert set(MODELS) == {"logreg", "lightgbm", "xgboost"}
    with pytest.raises(ValueError, match="unknown model"):
        ModelFactory.create("catboost")


@pytest.mark.parametrize("name", MODELS)
def test_fit_predict_and_importance(name, split):
    train, test = split
    strategy = ModelFactory.create(name, seed=0)
    pipeline = fit_pipeline(strategy, train, strategy.default_params(), BalancedReweighting())
    proba = pipeline.predict_proba(test.X)[:, 1]
    assert proba.shape == (len(test.y),)
    assert np.all((proba >= 0) & (proba <= 1))

    names = list(pipeline.named_steps["preprocess"].get_feature_names_out())
    importance = strategy.feature_importance(pipeline.named_steps["model"], names)
    assert len(importance) == len(names)
    assert importance.sum() == pytest.approx(1.0)
    # The generator makes num_signal the strongest feature.
    assert importance.index[0] == "num_signal"


@pytest.mark.parametrize("name", MODELS)
def test_search_space_round_trips(name):
    strategy = ModelFactory.create(name)
    trial = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0)).ask()
    params = strategy.suggest_params(trial)
    assert strategy.suggest_params(optuna.trial.FixedTrial(trial.params)) == params
