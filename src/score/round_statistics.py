"""Post hoc binomial summaries for ordered groups (Supplementary Method 24.2)."""

from collections.abc import Iterable, Mapping, Set
from math import erfc, sqrt
from numbers import Integral
from statistics import NormalDist

from scipy.stats import fisher_exact


def _group(hits: int, n: int) -> tuple[int, int]:
    if any(isinstance(v, bool) or not isinstance(v, Integral) for v in (hits, n)):
        raise ValueError("Counts must be integers")
    # Use Python integers for exact products, including for NumPy scalar inputs.
    hits, n = int(hits), int(n)
    if n < 1 or not 0 <= hits <= n:
        raise ValueError("Expected a positive total and 0 <= hits <= total")
    return hits, n


def _groups(hits: Iterable[int], totals: Iterable[int]) -> list[tuple[int, int]]:
    if any(isinstance(v, (Mapping, Set, str, bytes)) for v in (hits, totals)):
        raise ValueError("Counts must be ordered sequences")
    try:
        pairs = [_group(h, n) for h, n in zip(hits, totals, strict=True)]
    except TypeError as exc:
        raise ValueError("Expected two sequences of counts") from exc
    if len(pairs) < 2:
        raise ValueError("At least two groups are required")
    return pairs


def wilson_interval(hits: int, n: int) -> tuple[float, float]:
    """Return the two-sided 95% Wilson score interval without continuity correction."""
    hits, n = _group(hits, n)
    z = NormalDist().inv_cdf(0.975)
    center = hits + z**2 / 2
    spread = z * sqrt(hits * (n - hits) / n + z**2 / 4)
    lower = (center - spread) / (n + z**2) if hits else 0.0
    upper = (center + spread) / (n + z**2) if hits < n else 1.0
    return lower, upper


def trend_test(hits: Iterable[int], totals: Iterable[int]) -> dict[str, float]:
    """Two-sided Cochran–Armitage score test with group scores 0, …, k−1."""
    pairs = _groups(hits, totals)
    cases = sum(h for h, _ in pairs)
    n = sum(total for _, total in pairs)
    if cases in (0, n):
        raise ValueError("Trend requires both successes and failures")

    # Center the scores using each group's actual size. Keep integer sums until
    # the last division to avoid cancellation when proportions nearly agree.
    weighted_cases = sum(i * h for i, (h, _) in enumerate(pairs))
    weighted_n = sum(i * total for i, (_, total) in enumerate(pairs))
    weighted_n2 = sum(i**2 * total for i, (_, total) in enumerate(pairs))
    contrast = n * weighted_cases - cases * weighted_n
    variance_term = cases * (n - cases) * (n * weighted_n2 - weighted_n**2)
    chi2 = n * contrast**2 / variance_term
    return {"chi2": chi2, "p_value": erfc(sqrt(chi2 / 2))}


def fisher_endpoints(hits: Iterable[int], totals: Iterable[int]) -> float:
    """Unadjusted two-sided Fisher exact p-value for the first and last groups."""
    pairs = _groups(hits, totals)
    table = [[h, n - h] for h, n in (pairs[0], pairs[-1])]
    return float(fisher_exact(table, alternative="two-sided").pvalue)
