import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from benchmark_lasso import (
    lasso_selection,
    ridge_fit,
    predict,
    neighborhood,
)


def test_lasso_feature_budget():
    rng = np.random.default_rng(2026)
    z = rng.normal(size=(200, 6))
    y = 3 * z[:, 0] + z[:, 1]
    w = np.ones(len(y))

    cols = lasso_selection(z, y, w, 2)

    assert len(cols) <= 2
    assert 0 in cols


def test_lasso_recovers_relevant_features():
    rng = np.random.default_rng(7)
    z = rng.normal(size=(300, 5))
    y = 4 * z[:, 0] - 2 * z[:, 3]
    w = np.ones(len(y))

    cols = lasso_selection(z, y, w, 2)

    assert set(cols) == {0, 3}


def test_weighted_ridge_prediction():
    rng = np.random.default_rng(7)
    z = rng.normal(size=(300, 3))
    y = 0.5 + 0.2 * z[:, 0]
    w = np.ones(len(y))

    cols = np.array([0])
    coef = ridge_fit(z, y, w, cols)
    pred = predict(z, cols, coef)

    assert np.mean(np.abs(y - pred)) < 0.001


def test_independent_perturbations():
    class MockModel:
        def predict_proba(self, x):
            p = np.full(len(x), 0.5)
            return np.column_stack([1-p, p])

    rng = np.random.default_rng(7)
    bg = rng.normal(size=(100, 4))
    x = bg[0]

    a, _, _ = neighborhood(
        x, bg, MockModel(), 100, 2026, False
    )

    b, _, _ = neighborhood(
        x, bg, MockModel(), 100, 9026, False
    )

    assert a.shape == b.shape
    assert not np.array_equal(a, b)
