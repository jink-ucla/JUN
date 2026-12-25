"""Cluster-bootstrap Kendall tau-b helpers, as used by every readout.

weights_for() draws multinomial cluster weights (one row per bootstrap replicate); bootstrap_tau() applies
the same draws to any pair of score vectors, so draws are paired across systems. matrices() and
tau_from_components() give the tie-aware tau-b of a weighted resample exactly, including duplicate
cluster draws; interval() summarizes the replicates (percentile 95% interval, valid/undefined counts).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import kendalltau


def matrices(x: np.ndarray, y: np.ndarray, groups: list[str]) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Tie-aware Kendall pair statistics grouped by bootstrap source.

    The quadratic form accounts for duplicate cluster draws exactly, including
    cross-copy comparisons. Self copies tie on both axes and add no statistic.
    """
    keys = sorted(set(groups))
    mapping = {k: i for i, k in enumerate(keys)}
    membership = np.zeros((len(keys), len(groups)), dtype=float)
    membership[[mapping[k] for k in groups], np.arange(len(groups))] = 1
    dx = np.sign(x[:, None] - x[None, :])
    dy = np.sign(y[:, None] - y[None, :])
    return (keys, *[0.5 * membership @ m @ membership.T for m in (dx * dy, np.abs(dx), np.abs(dy))])


def tau_from_components(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    denominator = np.sqrt(b * c)
    result = np.full(np.shape(a), np.nan, dtype=float)
    np.divide(a, denominator, out=result, where=denominator > 0)
    return result


def interval(observed: float | None, values: np.ndarray) -> dict[str, Any]:
    finite = values[np.isfinite(values)]
    return {'estimate': observed if observed is not None and math.isfinite(observed) else None,
            'ci95': np.percentile(finite, [2.5, 97.5]).tolist() if len(finite) else [None, None],
            'bootstrap_valid': len(finite), 'bootstrap_undefined': len(values) - len(finite)}


def bootstrap_tau(x: np.ndarray, y: np.ndarray, groups: list[str], weights: np.ndarray,
                  *, within: bool = False) -> tuple[dict[str, Any], np.ndarray]:
    keys, a, b, c = matrices(x, y, groups)
    if weights.shape[1] != len(keys):
        raise ValueError('bootstrap group dimensions mismatch')
    if within:
        a, b, c = np.diag(a), np.diag(b), np.diag(c)
        samples = tau_from_components(weights @ a, weights @ b, weights @ c)
        observed = float(tau_from_components(np.array(a.sum()), np.array(b.sum()), np.array(c.sum())))
    else:
        quadratic = lambda m: np.sum((weights @ m) * weights, axis=1)
        samples = tau_from_components(quadratic(a), quadratic(b), quadratic(c))
        observed = float(tau_from_components(np.array(a.sum()), np.array(b.sum()), np.array(c.sum())))
        reference = float(kendalltau(x, y).statistic)
        if not (np.isnan(observed) and np.isnan(reference)) and not np.isclose(observed, reference, atol=1e-12):
            raise AssertionError('grouped estimator disagrees with independent SciPy tau-b')
    return interval(observed, samples), samples


def weights_for(groups: list[str], repeats: int, seed: int) -> np.ndarray:
    n = len(set(groups))
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=repeats).astype(float)
