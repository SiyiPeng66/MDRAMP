"""Post-campaign calibration metrics for frozen binary probabilities."""

from __future__ import annotations

import math
from numbers import Integral

import numpy as np


def _validated(y_true, probability):
    if np.ma.is_masked(y_true) or np.ma.is_masked(probability):
        raise ValueError("Masked observations cannot be evaluated")
    y, p = np.asarray(y_true), np.asarray(probability)
    if y.dtype.kind not in "biuf" or p.dtype.kind not in "biuf":
        raise ValueError("Outcomes and probabilities must be real numbers")
    if y.ndim != 1 or not y.size or y.shape != p.shape:
        raise ValueError("Expected nonempty, matched vectors of outcomes and probabilities")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("Outcomes must be binary")
    if not (np.isfinite(p) & (p >= 0) & (p <= 1)).all():
        raise ValueError("Probabilities must be finite and in [0, 1]")
    return y.astype(float, copy=False), p.astype(float, copy=False)


def brier_score(y_true: np.ndarray, probability: np.ndarray) -> float:
    y, p = _validated(y_true, probability)
    return float(np.mean((p - y) ** 2))


def negative_log_likelihood(y_true: np.ndarray, probability: np.ndarray, eps: float = 1e-7) -> float:
    y, p = _validated(y_true, probability)
    if not math.isfinite(eps) or not 0 < eps < 0.5:
        raise ValueError("eps must be finite and between 0 and 0.5")
    likelihood = np.where(y == 1, p, 1.0 - p)
    return float(-np.mean(np.log(np.clip(likelihood, eps, 1 - eps))))


def expected_calibration_error(y_true: np.ndarray, probability: np.ndarray, bins: int = 10) -> float:
    y, p = _validated(y_true, probability)
    if isinstance(bins, bool) or not isinstance(bins, Integral) or bins < 1:
        raise ValueError("bins must be a positive integer")
    # Compare with the nearest boundary directly, since 0.29 * 100 rounds
    # below 29. Bins are left-closed and the last one also includes 1.0.
    bins = int(bins)
    boundary = np.rint(p * bins)
    indices = np.minimum(boundary - (p < boundary / bins), bins - 1)
    _, group = np.unique(indices, return_inverse=True)
    return float(np.abs(np.bincount(group, weights=p - y)).sum() / y.size)
