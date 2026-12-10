"""pytest -q Source/tests"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
import numpy as np
from lime_core import explain_tabular
from run_experiments import make_credit_data, evaluate_for_seed


def pred(X):
    p = 1/(1+np.exp(-(1.5 * X[:, 0] - .7 * X[:, 1])))
    return np.column_stack((1-p, p))


def test_reproducible_data():
    a = make_credit_data(7)
    b = make_credit_data(7)
    for (x1, y1), (x2, y2) in zip(a, b):
        assert np.array_equal(x1, x2) and np.array_equal(y1, y2)


def test_lime_recovers_local_sign():
    rng = np.random.default_rng(1)
    bg = rng.normal(size=(500, 2))
    e = explain_tabular(pred, np.array([.3, -.1]), bg, top_k=2, seed=7)
    assert e.coefficients[0] > 0 and e.coefficients[1] < 0


def test_lime_repeatable():
    bg = np.random.default_rng(1).normal(size=(250, 2))
    a = explain_tabular(pred, [0., 0.], bg, top_k=2, seed=3)
    b = explain_tabular(pred, [0., 0.], bg, top_k=2, seed=3)
    assert np.array_equal(a.coefficients, b.coefficients)


def test_lime_rejects_wrong_shape():
    import pytest
    with pytest.raises(ValueError):
        explain_tabular(pred, [1.,2.,3.], np.ones((5, 2)))


def test_local_fidelity():
    bg = np.random.default_rng(1).normal(size=(400, 2))
    e = explain_tabular(pred, [.2, -.4], bg, top_k=2, seed=2)
    assert e.fidelity_r2 is not None
    assert e.fidelity_r2 > .90


def test_data_shift_is_visible():
    a, _ = evaluate_for_seed(7)
    assert a['all_validation_acc'] > a['all_deployment_acc']
    assert a['no_shortcut_deployment_acc'] > a['all_deployment_acc']
