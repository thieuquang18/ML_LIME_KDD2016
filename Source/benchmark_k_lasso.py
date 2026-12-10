import csv
import json
import platform
from pathlib import Path

import numpy as np
import sklearn
from sklearn.linear_model import lars_path

from lime_core import (
    weighted_r2,
    STD_FLOOR,
    NOISE_SCALE,
    RIDGE_ALPHA,
    BINARY_PROB_FLOOR,
)
from run_experiments import make_credit_data, create_model

OUT = Path(__file__).resolve().parent / "results"
SEEDS = [7, 17, 27, 37, 47, 57, 67, 77]
K = 4


def neighborhood(x, background, model, n, seed, anchor):
    rng = np.random.default_rng(seed)
    std = np.maximum(background.std(axis=0), STD_FLOOR)

    samples = x + rng.normal(
        size=(n, len(x))
    ) * std * NOISE_SCALE

    for j in range(len(x)):
        if np.isin(background[:, j], [0, 1]).all():
            p = np.clip(
                background[:, j].mean(),
                BINARY_PROB_FLOOR,
                1 - BINARY_PROB_FLOOR
            )
            samples[:, j] = rng.binomial(1, p, n)

    if anchor:
        samples[0] = x

    z = (samples - x) / std
    w = np.exp(-np.sum(z ** 2, axis=1) / 1.8 ** 2)
    y = model.predict_proba(samples)[:, 1]

    return z, y, w


def ridge_fit(z, y, w, cols):
    a = np.column_stack([np.ones(len(z)), z[:, cols]])
    penalty = np.diag([0.0] + [RIDGE_ALPHA] * len(cols))

    return np.linalg.solve(
        a.T @ (w[:, None] * a) + penalty,
        a.T @ (w * y)
    )



def weighted_least_squares(z, y, w, cols):
    a = np.column_stack([
        np.ones(len(z)), z[:, cols]
    ])

    root = np.sqrt(w)

    coef, _, _, _ = np.linalg.lstsq(
        a * root[:, None],
        y * root,
        rcond=None
    )

    return coef


def predict(z, cols, coef):
    return coef[0] + z[:, cols] @ coef[1:]


def lasso_selection(z, y, w, k):
    xc = z - np.average(z, axis=0, weights=w)
    yc = y - np.average(y, weights=w)
    root = np.sqrt(w)

    path = lars_path(
        xc * root[:, None],
        yc * root,
        method="lasso",
        return_n_iter=False
    )[2]

    for coef in path.T[::-1]:
        cols = np.flatnonzero(np.abs(coef) > 1e-10)

        if len(cols) <= k:
            return cols

    return np.array([], dtype=int)


def main():
    OUT.mkdir(exist_ok=True)
    rows = []

    for seed in SEEDS:
        (xtr, ytr), _, (xr, _) = make_credit_data(seed)
        model = create_model(seed + 20).fit(xtr, ytr)

        for i in range(12):
            case = 101 + 4 * i
            x = xr[case]

            z, y, w = neighborhood(
                x, xtr, model, 700, 2026 + i, True
            )

            zt, yt, wt = neighborhood(
                x, xtr, model, 350, 9026 + i, False
            )

            full = ridge_fit(
                z, y, w, np.arange(z.shape[1])
            )

            ridge_cols = np.argsort(
                -np.abs(full[1:])
            )[:K]

            lasso_cols = lasso_selection(z, y, w, K)

            for method, cols in [
                ("ridge_top_k", ridge_cols),
                ("lasso_path", lasso_cols),
                ("k_lasso_wls", lasso_cols)
            ]:
                coef = (
                    weighted_least_squares(z, y, w, cols)
                    if method == "k_lasso_wls"
                    else ridge_fit(z, y, w, cols)
                )
                pred = predict(zt, cols, coef)

                assert len(cols) <= K
                assert np.isfinite(pred).all()

                rows.append({
                    "seed": seed,
                    "case": case,
                    "method": method,
                    "n_features": len(cols),
                    "train_r2": weighted_r2(
                        y, predict(z, cols, coef), w
                    ),
                    "heldout_r2": weighted_r2(yt, pred, wt),
                    "heldout_mae": float(
                        np.average(np.abs(yt - pred), weights=wt)
                    ),
                    "shortcut_selected": int(5 in cols)
                })

        print(f"Completed seed {seed}", flush=True)

    with (OUT / "k_lasso_benchmark.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "scope": "Controlled LASSO-path comparison",
        "n_cases": 96,
        "n_seeds": len(SEEDS),
        "training_perturbations": 700,
        "heldout_perturbations": 350,
        "max_features": K,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "methods": {}
    }

    for method in ["ridge_top_k", "lasso_path", "k_lasso_wls"]:
        subset = [
            r for r in rows if r["method"] == method
        ]

        metrics = {}

        for key in [
            "train_r2",
            "heldout_r2",
            "heldout_mae",
            "shortcut_selected",
            "n_features"
        ]:
            values = [
                r[key] for r in subset
                if r[key] is not None
            ]

            metrics[key] = (
                float(np.mean(values)) if values else None
            )

        summary["methods"][method] = metrics

    (OUT / "k_lasso_benchmark.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
