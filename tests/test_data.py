import numpy as np
import pytest

from tabboost.data import CHURN, OpenMLSource


def test_column_roles_and_types(dataset):
    assert set(dataset.categorical) | set(dataset.numeric) == set(dataset.X.columns)
    assert not set(dataset.categorical) & set(dataset.numeric)
    for col in dataset.numeric:
        assert dataset.X[col].dtype == float
    for col in dataset.categorical:
        assert dataset.X[col].map(type).eq(str).all()
    assert "target" not in dataset.X.columns


def test_synthetic_is_imbalanced(dataset):
    assert 0.10 < dataset.positive_rate < 0.20


def test_holdout_split_is_disjoint_and_stratified(dataset, split):
    train, test = split
    assert len(train.y) + len(test.y) == len(dataset.y)
    assert abs(train.positive_rate - test.positive_rate) < 0.02
    # Rows are unique in the synthetic data, so any overlap would show up in a join.
    assert train.X.merge(test.X, how="inner").empty


@pytest.mark.network
def test_openml_churn_loads(tmp_path):
    data = OpenMLSource(CHURN, cache_dir=tmp_path).load()
    assert data.X.shape == (5000, 19)
    assert "phone_number" not in data.X.columns
    assert np.isclose(data.positive_rate, 707 / 5000)
