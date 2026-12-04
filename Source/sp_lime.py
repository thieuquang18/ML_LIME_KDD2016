"""SP-LIME (Ribeiro et al., KDD 2016, section 4) over existing text LIME explanations.

W[i,j] = absolute local surrogate coefficient of word j in instance i.
I[j] = sqrt(sum_i W[i,j]) for *text*, as specified by the original paper.
Coverage(V) = sum_j I[j] * 1[exists i in V: W[i,j] > 0].
The greedy algorithm maximizes marginal weighted coverage, with a stable tie-break.
This selects representative explanations, not classifier predictions or people.
"""
from __future__ import annotations

from math import isfinite
import numpy as np


def explanation_matrix(explanations: list[dict]) -> tuple[np.ndarray, list[str]]:
    if not explanations:
        raise ValueError('At least one explanation is required')
    words = sorted({str(f['word']).lower() for e in explanations for f in e.get('features', [])})
    if not words:
        raise ValueError('No explanation features found')
    col = {word: j for j, word in enumerate(words)}
    W = np.zeros((len(explanations), len(words)), dtype=float)
    for i, e in enumerate(explanations):
        seen = set()
        for f in e.get('features', []):
            word = str(f['word']).lower()
            if word in seen:
                raise ValueError(f'Duplicate normalized feature in explanation {i}: {word}')
            seen.add(word)
            value = float(f['weight'])
            if not isfinite(value):
                raise ValueError('Non-finite coefficient')
            W[i, col[word]] = abs(value)
    return W, words


def global_importance(W: np.ndarray) -> np.ndarray:
    arr = _checked_matrix(W)
    return np.sqrt(arr.sum(axis=0))


def _checked_matrix(W: np.ndarray) -> np.ndarray:
    arr = np.asarray(W, dtype=float)
    if arr.ndim != 2 or not arr.size or not np.all(np.isfinite(arr)) or np.any(arr < 0):
        raise ValueError('W must be nonempty, finite, nonnegative 2-D')
    return arr


def weighted_coverage(W: np.ndarray, rows: list[int], I: np.ndarray | None = None) -> float:
    arr = _checked_matrix(W)
    weights = global_importance(arr) if I is None else np.asarray(I, dtype=float)
    if weights.shape != (arr.shape[1],) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError('I must be finite and nonnegative with one weight per feature')
    if not rows:
        return 0.0
    if any(i < 0 or i >= arr.shape[0] for i in rows) or len(set(rows)) != len(rows):
        raise ValueError('Invalid or duplicate selected row')
    return float(weights[np.any(arr[rows] > 0, axis=0)].sum())


def greedy_pick(W: np.ndarray, budget: int, I: np.ndarray | None = None) -> tuple[list[int], list[float]]:
    arr = _checked_matrix(W)
    if not isinstance(budget, int) or budget < 0 or budget > arr.shape[0]:
        raise ValueError('budget must be in [0, n_instances]')
    weights = global_importance(arr) if I is None else np.asarray(I, dtype=float)
    if weights.shape != (arr.shape[1],) or np.any(weights < 0) or not np.all(np.isfinite(weights)):
        raise ValueError('Invalid importance weights')
    covered = np.zeros(arr.shape[1], dtype=bool)
    available = np.ones(arr.shape[0], dtype=bool)
    result, progress = [], []
    for _ in range(budget):
        gains = np.where(available, (arr > 0) @ (weights * (~covered)), -1.)
        idx = int(np.argmax(gains))  # tie: earliest original example
        if gains[idx] <= 0.0:
            break  # |V| <= B in paper, no pointless picks
        result.append(idx)
        available[idx] = False
        covered |= arr[idx] > 0
        progress.append(float(weights[covered].sum()))
    return result, progress


def random_baseline(W: np.ndarray, budget: int, trials: int = 1000, seed: int = 2026) -> np.ndarray:
    arr = _checked_matrix(W)
    if not 0 <= budget <= arr.shape[0] or trials < 1:
        raise ValueError('Invalid budget or trials')
    I = global_importance(arr)
    rng = np.random.default_rng(seed)
    return np.array([weighted_coverage(arr, rng.choice(arr.shape[0], size=budget, replace=False).tolist(), I)
                     for _ in range(trials)], dtype=float)
