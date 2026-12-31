import json

import numpy as np
import pytest

from src.score.paired_auc import paired_auc


def test_half_credit_and_direction():
    result = paired_auc([1, 0, 1, 0], [3, 1, 1, 2], [0, 1, 0, 1], replicates=40)
    assert result["score_a"]["estimate"] == 0.625
    assert result["score_b"] == {"estimate": 0.0, "ci95": [0.0, 0.0]}
    assert result["difference_a_minus_b"]["estimate"] == 0.625
    json.dumps(result, allow_nan=False)


def test_bootstrap_matches_explicit_pair_count():
    y = np.array([0, 1, 0, 0, 1, 0, 1])
    a = np.array([3, 4, 2, 1, 2, 4, 2])
    b = np.array([5, 0, 1, 3, 3, 1, 2])
    result = paired_auc(y, a, b, seed=47, replicates=97)
    rng = np.random.default_rng(47)
    pos = rng.choice(np.flatnonzero(y == 1), (97, 3))
    neg = rng.choice(np.flatnonzero(y == 0), (97, 4))

    def count(scores):
        delta = scores[pos, None] - scores[neg][:, None, :]
        return ((delta > 0) + 0.5 * (delta == 0)).mean(axis=(1, 2))

    x, z = count(a), count(b)
    for key, values in (("score_a", x), ("score_b", z), ("difference_a_minus_b", x - z)):
        assert result[key]["ci95"] == pytest.approx(np.percentile(values, [2.5, 97.5]))


def test_equal_scores_keep_zero_difference_across_batches():
    x = np.array([0.1, 0.4, 0.3, 0.2, 0.2])
    result = paired_auc([0, 1, 0, 1, 0], x, 2 * x)
    assert result["score_a"]["ci95"][0] < result["score_a"]["ci95"][1]
    assert result["difference_a_minus_b"] == {"estimate": 0.0, "ci95": [0.0, 0.0]}
    assert result == paired_auc([0, 1, 0, 1, 0], x, 2 * x, replicates=10000, seed=11)


@pytest.mark.parametrize("column", ["y_true", "score_a", "score_b"])
@pytest.mark.parametrize("bad", [
    [], [0], [0, np.nan], [np.inf, 0], [[0], [1]], ["0", "1"],
    [0j, 1j], np.ma.array([0, 1], mask=[False, True]),
])
def test_invalid_observations(column, bad):
    inputs = dict(y_true=[0, 1], score_a=[0, 1], score_b=[0, 1])
    inputs[column] = bad
    with pytest.raises(ValueError):
        paired_auc(**inputs)


@pytest.mark.parametrize("labels", [[1, 1], [0, 0], [0, 0.5], [2, 1]])
def test_requires_binary_outcomes_and_both_classes(labels):
    with pytest.raises(ValueError):
        paired_auc(labels, [0, 1], [1, 0])


@pytest.mark.parametrize("option", ["replicates", "seed"])
@pytest.mark.parametrize("value", [-1, 1.5, True, None])
def test_invalid_options(option, value):
    with pytest.raises(ValueError, match=option):
        paired_auc([0, 1], [0, 1], [1, 0], **{option: value})


def test_replicate_count_must_be_positive():
    with pytest.raises(ValueError, match="replicates"):
        paired_auc([0, 1], [0, 1], [1, 0], replicates=0)
