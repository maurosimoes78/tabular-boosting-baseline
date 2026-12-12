import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from tabboost.metrics import score_all

Y = np.array([0, 0, 0, 0, 1, 0, 1, 0, 0, 1])


def test_perfect_ranking():
    scores = score_all(Y, Y.astype(float))
    assert scores["roc_auc"] == 1.0
    assert scores["pr_auc"] == 1.0
    assert scores["brier"] == 0.0


def test_inverted_ranking_has_zero_roc_auc():
    assert score_all(Y, 1.0 - Y)["roc_auc"] == 0.0


def test_matches_sklearn():
    proba = np.random.default_rng(0).uniform(size=Y.size)
    scores = score_all(Y, proba)
    assert scores["roc_auc"] == pytest.approx(roc_auc_score(Y, proba))
    assert scores["pr_auc"] == pytest.approx(average_precision_score(Y, proba))


def test_random_scores_pr_auc_near_prevalence():
    rng = np.random.default_rng(1)
    y = (rng.uniform(size=20000) < 0.1).astype(int)
    scores = score_all(y, rng.uniform(size=y.size))
    assert scores["roc_auc"] == pytest.approx(0.5, abs=0.02)
    assert scores["pr_auc"] == pytest.approx(y.mean(), abs=0.02)


def test_rejects_single_class_and_shape_mismatch():
    with pytest.raises(ValueError):
        score_all(np.zeros(5), np.zeros(5))
    with pytest.raises(ValueError):
        score_all(Y, np.zeros(3))
