"""Statistical methodology for paper §4.5.3.

  - bootstrap_ci             : 95% bootstrap CI (B=10000) on any metric
  - paired_bootstrap         : differences of paired predictions
  - mcnemar_test             : binary-classification mid-p McNemar's test
  - wilcoxon_signed          : non-parametric cross-seed comparison
  - bonferroni_correct       : multiple comparison correction
  - cohen_d                  : effect size
"""
from __future__ import annotations

import math
from typing import Callable, Sequence, Tuple

import numpy as np
from scipy import stats


# =============================================================================
def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 10000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    rng = np.random.default_rng(int(seed))
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    boots = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        boots[i] = float(statistic(arr[idx]))
    alpha = (1 - confidence_level) / 2.0
    lo = float(np.quantile(boots, alpha))
    hi = float(np.quantile(boots, 1 - alpha))
    point = float(statistic(arr))
    return point, lo, hi


def paired_bootstrap(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = 10000,
    seed: int = 42,
) -> Tuple[float, float, float, float]:
    """Returns mean diff, 95% CI lo/hi, two-sided p-value."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    diff = a - b
    rng = np.random.default_rng(int(seed))
    n = len(diff)
    boots = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        boots[i] = float(diff[idx].mean())
    lo, hi = np.quantile(boots, 0.025), np.quantile(boots, 0.975)
    mean = float(diff.mean())
    # two-sided bootstrap p
    p = 2 * min(float((boots >= 0).mean()), float((boots <= 0).mean()))
    return mean, float(lo), float(hi), p


# =============================================================================
def mcnemar_test(y_true: Sequence[int], y_a: Sequence[int], y_b: Sequence[int],
                 mid_p: bool = True) -> Tuple[float, float]:
    """Mid-p exact McNemar's test for paired binary classifiers."""
    y_t = np.asarray(y_true)
    a = np.asarray(y_a)
    b = np.asarray(y_b)
    # A wrong, B right
    n01 = int(((a != y_t) & (b == y_t)).sum())
    # A right, B wrong
    n10 = int(((a == y_t) & (b != y_t)).sum())
    n = n01 + n10
    if n == 0:
        return 0.0, 1.0
    # exact binomial two-sided
    k = min(n01, n10)
    p = 2 * stats.binom.cdf(k, n, 0.5)
    if mid_p:
        p -= stats.binom.pmf(k, n, 0.5)
    p = float(min(1.0, max(0.0, p)))
    stat = float(n01 - n10) / max(1.0, math.sqrt(n))
    return stat, p


# =============================================================================
def wilcoxon_signed(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    """Wilcoxon signed-rank for paired cross-seed metrics."""
    res = stats.wilcoxon(np.asarray(a), np.asarray(b),
                          alternative="two-sided", zero_method="zsplit")
    return float(res.statistic), float(res.pvalue)


# =============================================================================
def bonferroni_correct(p_values: Sequence[float], n_comparisons: int = None,
                       alpha: float = 0.05) -> Tuple[Sequence[float], float]:
    """Returns (adjusted_p, alpha_corrected)."""
    n = n_comparisons or len(p_values)
    alpha_c = alpha / n
    adj = [min(1.0, p * n) for p in p_values]
    return adj, float(alpha_c)


# =============================================================================
def cohen_d(a: Sequence[float], b: Sequence[float]) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n1, n2 = len(a), len(b)
    s1, s2 = a.std(ddof=1), b.std(ddof=1)
    pooled = math.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / max(1, n1 + n2 - 2))
    if pooled == 0:
        return 0.0
    return float((a.mean() - b.mean()) / pooled)
