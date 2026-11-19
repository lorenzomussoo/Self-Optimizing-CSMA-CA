"""
Statistical Utilities for Network Protocol Performance Evaluation.
Implements 95% Confidence Intervals (Student's t), interval overlap rules,
skewed distribution summaries (Median, 95th percentile), and geometric mean.
"""

from dataclasses import dataclass
from typing import Sequence
import numpy as np


@dataclass
class CIResult:
    n: int
    mean: float
    std: float
    margin: float
    ci_low: float
    ci_high: float

    def format(self, decimals: int = 4, as_pct: bool = False) -> str:
        scale = 100.0 if as_pct else 1.0
        unit = "%" if as_pct else ""
        return (
            f"{self.mean * scale:.{decimals}f}{unit} "
            f"± {self.margin * scale:.{decimals}f}{unit} "
            f"(95% CI: [{self.ci_low * scale:.{decimals}f}, {self.ci_high * scale:.{decimals}f}], n={self.n})"
        )


@dataclass
class SkewedSummary:
    n: int
    mean: float
    median: float
    p05: float
    p95: float
    p99: float
    cov: float  # Coefficient of Variation (s / mean)


def _t_crit_95(df: int) -> float:
    """Two-tailed 95% Student's t critical value (alpha=0.05) without SciPy OpenMP conflicts."""
    table = {
        1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
        6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
        16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
        24: 2.064, 29: 2.045, 30: 2.042, 49: 2.010, 99: 1.984,
    }
    if df in table:
        return table[df]
    # Cornish-Fisher asymptotic expansion for df > 20 (accurate to <1e-4)
    z = 1.959963984540054
    return z + (z**3 + z) / (4.0 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96.0 * df**2)


def compute_ci_95(samples: Sequence[float]) -> CIResult:
    """
    Computes empirical mean, sample std (ddof=1), and 95% Confidence Interval
    using Student's t-distribution: mean ± t_{0.975, n-1} * s / sqrt(n).
    """
    arr = np.asarray(samples, dtype=np.float64)
    n = arr.size
    if n == 0:
        return CIResult(0, 0.0, 0.0, 0.0, 0.0, 0.0)
    mean = float(np.mean(arr))
    if n == 1:
        return CIResult(1, mean, 0.0, 0.0, mean, mean)

    std = float(np.std(arr, ddof=1))
    t_crit = _t_crit_95(n - 1)
    margin = t_crit * (std / np.sqrt(n))
    return CIResult(
        n=n,
        mean=mean,
        std=std,
        margin=margin,
        ci_low=mean - margin,
        ci_high=mean + margin,
    )


def compare_intervals(res_a: CIResult, res_b: CIResult) -> str:
    """
    Compares two 95% Confidence Intervals:
    - No overlap -> statistically different (at 95% confidence)
    - Overlap and one contains the other mean -> not statistically different
    - Overlap and neither contains the other mean -> finer test needed (paired t-test)
    """
    no_overlap = (res_a.ci_high < res_b.ci_low) or (res_b.ci_high < res_a.ci_low)
    if no_overlap:
        return "DIFFERENT (no overlap)"

    a_contains_b = res_a.ci_low <= res_b.mean <= res_a.ci_high
    b_contains_a = res_b.ci_low <= res_a.mean <= res_b.ci_high
    if a_contains_b or b_contains_a:
        return "NOT DIFFERENT (overlap contains mean)"

    return "INCONCLUSIVE (overlap without containing mean -> paired t-test needed)"


def summarize_skewed(samples: Sequence[float]) -> SkewedSummary:
    """
    Summarises skewed distributions (such as packet access delays) using
    median, 5th/95th/99th percentiles, and coefficient of variation.
    """
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return SkewedSummary(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    cov = (std / mean) if mean > 0 else 0.0

    return SkewedSummary(
        n=int(arr.size),
        mean=mean,
        median=float(np.percentile(arr, 50)),
        p05=float(np.percentile(arr, 5)),
        p95=float(np.percentile(arr, 95)),
        p99=float(np.percentile(arr, 99)),
        cov=cov,
    )


def geometric_mean(factors: Sequence[float]) -> float:
    """Computes geometric mean (x1 * x2 * ... * xn)^(1/n) for multiplicative gains."""
    arr = np.asarray(factors, dtype=np.float64)
    return float(np.exp(np.mean(np.log(arr))))
