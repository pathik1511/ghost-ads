"""Lift estimators.

T = assignment, P = predicted exposure, G = ghost exposure, X = actual exposure, Y = outcome.
Every estimator pools the rows it needs, so splitting rows by stratum never changes a result.
Variances divide by n, not n - 1. Absolute lift intervals are estimate +/- z * standard error.
Relative lift intervals use Fieller's method, because a ratio's uncertainty is lopsided.
"""

import math
from collections.abc import Iterable
from statistics import NormalDist
from typing import NamedTuple


class Row(NamedTuple):
    """Totals over the users who share these values of T, P, G and stratum."""

    treated: bool
    predicted: bool
    ghost: bool  # control users only: would have been shown the ad, or was shown the PSA in a PSA test
    stratum: int
    n: int
    sum_y: float
    sum_y2: float
    n_exposed: int
    sum_xy: float
    sum_xy2: float


class Measure(NamedTuple):
    value: float
    se: float
    low: float
    high: float


class Result(NamedTuple):
    absolute: Measure
    relative: Measure  # absolute lift divided by the same users' mean outcome without ads
    warnings: tuple[str, ...] = ()


class _Group(NamedTuple):
    n: int
    sum_y: float
    sum_y2: float

    @property
    def mean(self) -> float:
        return self.sum_y / self.n

    @property
    def mean_variance(self) -> float:
        """Variance of the mean, which is the squared standard error."""
        return max(0.0, self.sum_y2 / self.n - self.mean**2) / self.n


def _all_users(rows: list[Row]) -> _Group:
    return _Group(sum(r.n for r in rows), sum(r.sum_y for r in rows), sum(r.sum_y2 for r in rows))


def _exposed_users(rows: list[Row]) -> _Group:
    return _Group(sum(r.n_exposed for r in rows), sum(r.sum_xy for r in rows), sum(r.sum_xy2 for r in rows))


def _compare(ads: _Group, no_ads: _Group, confidence: float) -> Result:
    """Lift of one group's mean over another's."""
    if not ads.n or not no_ads.n:
        raise ValueError("no users in one of the two groups")
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    m1, v1 = ads.mean, ads.mean_variance
    m0, v0 = no_ads.mean, no_ads.mean_variance
    warnings = []

    lift, se = m1 - m0, math.sqrt(v1 + v0)
    absolute = Measure(lift, se, lift - z * se, lift + z * se)

    relative_lift = relative_se = math.nan
    if m0 > 0:
        ratio = m1 / m0
        relative_lift, relative_se = ratio - 1, math.sqrt(v1 + ratio**2 * v0) / m0

    low, high = -math.inf, math.inf
    a = m0**2 - z**2 * v0
    if a > 0:  # the baseline is clearly above zero, so Fieller's quadratic has two finite ends
        root = z * math.sqrt(m1**2 * v0 + a * v1)
        low, high = (m1 * m0 - root) / a - 1, (m1 * m0 + root) / a - 1
    else:
        warnings.append("relative lift interval is unbounded: the baseline could be zero")
    if no_ads.sum_y == 0 or no_ads.sum_y**2 < 50 * no_ads.sum_y2:
        warnings.append("few purchases in the comparison group: intervals may be inaccurate")
    return Result(absolute, Measure(relative_lift, relative_se, low, high), tuple(warnings))


def itt(rows: Iterable[Row], confidence: float = 0.95) -> Result:
    """All treatment users vs all control users."""
    rows = list(rows)  # an iterable may only be readable once
    treatment = _all_users([r for r in rows if r.treated])
    control = _all_users([r for r in rows if not r.treated])
    return _compare(treatment, control, confidence)


def psa(rows: Iterable[Row], confidence: float = 0.95) -> Result:
    """Exposed treatment users vs control users shown the PSA (G=1)."""
    return ghost_ads(rows, confidence)


def ghost_ads(rows: Iterable[Row], confidence: float = 0.95) -> Result:
    """Exposed treatment users vs ghost-exposed control users (G=1)."""
    rows = list(rows)
    treatment = _exposed_users([r for r in rows if r.treated])
    control = _all_users([r for r in rows if not r.treated and r.ghost])
    return _compare(treatment, control, confidence)


def predicted_ghost_ads(rows: Iterable[Row], confidence: float = 0.95) -> Result:
    """LATE among P=1: difference in mean Y divided by difference in exposure rate.

    Warn when some exposed treatment users have P=0, because the LATE leaves them out.
    """
    raise NotImplementedError


def naive(rows: Iterable[Row], confidence: float = 0.95) -> Result:
    """Exposed vs unexposed users inside the treatment arm. Biased: always warn."""
    raise NotImplementedError
