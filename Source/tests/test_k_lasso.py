import sys
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1])
)

from benchmark_k_lasso import weighted_least_squares


def test_wls_recovers_linear_coefficients():
    rng = np.random.default_rng(2026)
    z = rng.normal(size=(200, 3))

    y = 0.4 + 0.2 * z[:, 0] - 0.1 * z[:, 2]
    w = rng.uniform(0.1, 1, len(z))

    coef = weighted_least_squares(
        z, y, w, np.array([0, 2])
    )

    np.testing.assert_allclose(
        coef, [0.4, 0.2, -0.1], atol=1e-9
    )


def test_wls_intercept_only():
    z = np.zeros((3, 2))
    y = np.array([0.2, 0.5, 0.8])
    w = np.array([1., 2., 3.])

    coef = weighted_least_squares(
        z, y, w, np.array([], dtype=int)
    )

    np.testing.assert_allclose(
        coef, [np.average(y, weights=w)]
    )
