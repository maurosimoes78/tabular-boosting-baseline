import numpy as np
import pytest

from tabboost.models import ModelFactory
from tabboost.pipeline import BalancedReweighting, NoReweighting, build_pipeline, fit_pipeline


def test_balanced_weight_is_negative_to_positive_ratio():
    y = np.array([0] * 90 + [1] * 10)
    assert BalancedReweighting().positive_weight(y) == pytest.approx(9.0)
    assert NoReweighting().positive_weight(y) == 1.0
    with pytest.raises(ValueError):
        BalancedReweighting().positive_weight(np.zeros(10))


@pytest.mark.parametrize(
    ("name", "scaled"), [("logreg", True), ("lightgbm", False), ("xgboost", False)]
)
def test_only_linear_model_scales_numerics(dataset, name, scaled):
    pipeline = build_pipeline(ModelFactory.create(name), dataset, {}, NoReweighting())
    numeric = pipeline.named_steps["preprocess"].transformers[0][1]
    assert ("scale" in numeric.named_steps) is scaled


def test_unseen_category_and_missing_values_are_handled(split):
    train, test = split
    strategy = ModelFactory.create("lightgbm")
    pipeline = fit_pipeline(strategy, train, strategy.default_params(), NoReweighting())
    X = test.X.head(5).copy()
    X["cat_signal"] = "never-seen"
    X["num_noise"] = np.nan
    assert np.isfinite(pipeline.predict_proba(X)[:, 1]).all()


def test_weight_reaches_each_estimator(dataset):
    weight = BalancedReweighting().positive_weight(dataset.y.to_numpy())

    def model_of(name):
        return build_pipeline(
            ModelFactory.create(name), dataset, {}, BalancedReweighting()
        ).named_steps["model"]

    assert model_of("lightgbm").get_params()["scale_pos_weight"] == pytest.approx(weight)
    assert model_of("xgboost").get_params()["scale_pos_weight"] == pytest.approx(weight)
    assert model_of("logreg").class_weight[1] == pytest.approx(weight)
