"""Retrospective paired AUROC estimates for archived, matched observations."""

from numbers import Integral

import numpy as np
from scipy.stats import rankdata


def _vector(values, name: str) -> np.ndarray:
    if np.ma.is_masked(values):
        raise ValueError(f"{name} contains missing observations")
    x = np.asarray(values)
    if x.ndim != 1 or not x.size or x.dtype.kind not in "biuf" or not np.isfinite(x).all():
        raise ValueError(f"{name} must be a nonempty, finite numeric vector")
    return x


def _auc(values: np.ndarray, positives: int):
    """Mann–Whitney identity for rows with the positive observations first."""
    ranks = rankdata(values, axis=-1, method="average")
    wins = ranks[..., :positives].sum(axis=-1) - positives * (positives + 1) / 2
    return wins / (positives * (values.shape[-1] - positives))


def paired_auc(y_true, score_a, score_b, *, replicates=10000, seed=11) -> dict:
    """Compare two archived scores on one common binary evaluation cohort.

    Larger values indicate the positive class. Each tied pair gets half credit.
    Percentile intervals use the same class-stratified resamples for both columns
    and their signed difference (A minus B). Observations must be independent.
    """
    for name, value, minimum in (("replicates", replicates, 1), ("seed", seed, 0)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")

    y = _vector(y_true, "y_true")
    a = _vector(score_a, "score_a")
    b = _vector(score_b, "score_b")
    if a.shape != y.shape or b.shape != y.shape:
        raise ValueError("y_true, score_a and score_b must have the same length")
    if not ((y == 0) | (y == 1)).all():
        raise ValueError("y_true must contain binary labels 0 and 1")
    positives = int(np.count_nonzero(y))
    negatives = len(y) - positives
    if not positives or not negatives:
        raise ValueError("AUROC requires observations in both classes")

    order = np.concatenate((np.flatnonzero(y == 1), np.flatnonzero(y == 0)))
    a, b = a[order], b[order]
    point_a, point_b = _auc(a, positives), _auc(b, positives)
    rng = np.random.default_rng(int(seed))
    # Bound the resampling workspace, keeping only two statistics per replicate.
    draws = np.empty((int(replicates), 2))
    batch_size = max(1, min(512, 65536 // len(y)))
    for start in range(0, len(draws), batch_size):
        batch = draws[start : start + batch_size]
        pos = rng.integers(positives, size=(len(batch), positives))
        neg = rng.integers(positives, len(y), size=(len(batch), negatives))
        indices = np.concatenate((pos, neg), axis=1)
        batch[:, 0] = _auc(a[indices], positives)
        batch[:, 1] = _auc(b[indices], positives)

    def summary(estimate, samples):
        return {"estimate": float(estimate), "ci95": np.percentile(samples, [2.5, 97.5]).tolist()}

    return {
        "score_a": summary(point_a, draws[:, 0]),
        "score_b": summary(point_b, draws[:, 1]),
        "difference_a_minus_b": summary(point_a - point_b, draws[:, 0] - draws[:, 1]),
    }
