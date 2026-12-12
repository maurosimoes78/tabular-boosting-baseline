import pytest

from tabboost.data import Dataset, SyntheticSource


@pytest.fixture(scope="session")
def dataset() -> Dataset:
    return SyntheticSource(n_samples=600, positive_rate=0.15, seed=7).load()


@pytest.fixture(scope="session")
def split(dataset: Dataset) -> tuple[Dataset, Dataset]:
    return dataset.train_test_split(test_size=0.25, seed=7)
