"""Synthetic count examples for the post hoc group statistics."""

import numpy as np
import pytest

from src.score.round_statistics import fisher_endpoints, trend_test, wilson_interval


def test_wilson_reference_and_boundaries():
    assert wilson_interval(5, 10) == pytest.approx((0.236593090512564, 0.763406909487436))
    assert wilson_interval(0, 10) == pytest.approx((0, 0.277532799862889))
    assert wilson_interval(10, 10) == pytest.approx((0.722467200137111, 1))


@pytest.mark.parametrize("counts", [(0, 0), (-1, 1), (2, 1), (1.0, 3), (True, 3), (1, False)])
def test_invalid_single_group(counts):
    with pytest.raises(ValueError):
        wilson_interval(*counts)


def test_unequal_groups_match_pooled_score_statistic():
    # Scores 0,1,2 give sum(n*x)=17, sum(n*x²)=29 and sum(hits*x)=12.
    expected = {"chi2": 14 * 32**2 / (8 * 6 * 117), "p_value": 0.11010549001287467}
    assert trend_test([1, 2, 5], [3, 5, 6]) == pytest.approx(expected)
    assert trend_test([5, 2, 1], [6, 5, 3]) == pytest.approx(expected)


def test_equal_rates_give_no_trend_with_numpy_inputs():
    hits = np.array([100_000, 200_000, 400_000], dtype=np.int32)
    assert trend_test(hits, 2 * hits) == {"chi2": 0.0, "p_value": 1.0}


@pytest.mark.parametrize("hits", [[0, 0], [3, 5]])
def test_constant_outcomes_have_undefined_trend(hits):
    with pytest.raises(ValueError, match="successes and failures"):
        trend_test(hits, [3, 5])
    assert fisher_endpoints(hits, [3, 5]) == 1


def test_fisher_uses_only_first_and_last_groups():
    # Two-sided hypergeometric probability for [[6, 2], [1, 4]].
    assert fisher_endpoints([6, 1], [8, 5]) == pytest.approx(4 / 39)
    assert fisher_endpoints([6, 10, 1], [8, 10, 5]) == pytest.approx(4 / 39)


@pytest.mark.parametrize("test", [trend_test, fisher_endpoints])
@pytest.mark.parametrize(
    "hits,totals",
    [
        ([], []),
        ([1], [2]),
        ([1, 2], [2, 3, 4]),
        ([1, 2, 3], [3, 4]),
        ([1, 0], [1, 0]),
        ([1, 5, 2], [2, 4, 3]),
        ([False, 1], [2, 3]),
        ([1, np.bool_(True)], [2, 3]),
        ([1, 1], [3, 2.0]),
        ({1, 2}, [3, 3]),
        (2, 5),
    ],
)
def test_group_inputs_are_validated(test, hits, totals):
    with pytest.raises(ValueError):
        test(hits, totals)
