"""Offline checks: they use generated data, so no download is needed."""
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as SklearnLR

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from linear_regression import LinearRegression  # noqa: E402


def make_data(seed=0, n=200, p=4, noise=0.3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    y = X @ rng.normal(size=p) + 2.5 + noise * rng.normal(size=n)
    return X, y


@pytest.mark.parametrize("seed", range(5))
def test_same_answer_as_sklearn(seed):
    X, y = make_data(seed)
    mine, reference = LinearRegression().fit(X, y), SklearnLR().fit(X, y)
    np.testing.assert_allclose(mine.w, reference.coef_, atol=1e-10)
    assert mine.b == pytest.approx(reference.intercept_)


def test_duplicate_column_still_predicts_correctly():
    X, y = make_data(noise=0)
    X = np.hstack([X, 2 * X[:, [0]]])
    np.testing.assert_allclose(LinearRegression().fit(X, y).predict(X).ravel(), y, atol=1e-8)


def test_evaluate_returns_column_and_mse():
    X, y = make_data()
    y_hat, mse = LinearRegression().fit(X, y).evaluate(X, y)
    assert y_hat.shape == (len(y), 1)
    assert mse == pytest.approx(np.mean((y_hat.ravel() - y) ** 2))


def test_predict_before_fit():
    with pytest.raises(RuntimeError):
        LinearRegression().predict(np.ones((2, 2)))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_missing_or_infinite_values_are_rejected(bad):
    X, y = make_data()
    X[0, 0] = bad
    with pytest.raises(ValueError):
        LinearRegression().fit(X, y)


def test_empty_or_mismatched_data_is_rejected():
    with pytest.raises(ValueError):
        LinearRegression().fit(np.empty((0, 2)), np.empty(0))
    with pytest.raises(ValueError):
        LinearRegression().fit(np.ones((3, 2)), np.ones(4))
