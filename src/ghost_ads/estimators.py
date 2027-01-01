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


def _minus(everyone: _Group, some: _Group) -> _Group:
    return _Group(everyone.n - some.n, everyone.sum_y - some.sum_y, everyone.sum_y2 - some.sum_y2)


def _z(confidence: float) -> float:
    return NormalDist().inv_cdf((1 + confidence) / 2)


def _ratio(top: float, bottom: float, top_var: float, bottom_var: float, cov: float, z: float) -> Measure:
    """top / bottom, with a delta-method standard error and a Fieller interval."""
    value = se = math.nan
    low, high = -math.inf, math.inf
    if bottom > 0:
        value = top / bottom
        se = math.sqrt(max(0.0, top_var - 2 * value * cov + value**2 * bottom_var)) / bottom
        a = bottom**2 - z**2 * bottom_var
        if a > 0:  # bottom is clearly above zero, so Fieller's quadratic has two finite ends
            b = top * bottom - z**2 * cov
            root = math.sqrt(max(0.0, b**2 - a * (top**2 - z**2 * top_var)))
            low, high = (b - root) / a, (b + root) / a
    return Measure(value, se, low, high)


def _warnings(relative: Measure, no_ads: _Group) -> tuple[str, ...]:
    warnings = []
    if relative.high == math.inf:
        warnings.append("relative lift interval is unbounded: the baseline could be zero")
    if no_ads.sum_y == 0 or no_ads.sum_y**2 < 50 * no_ads.sum_y2:
        warnings.append("few purchases in the comparison group: intervals may be inaccurate")
    return tuple(warnings)


def _compare(ads: _Group, no_ads: _Group, confidence: float) -> Result:
    """Lift of one group's mean over another's."""
    if not ads.n or not no_ads.n:
        raise ValueError("no users in one of the two groups")
    z = _z(confidence)
    lift, se = ads.mean - no_ads.mean, math.sqrt(ads.mean_variance + no_ads.mean_variance)
    absolute = Measure(lift, se, lift - z * se, lift + z * se)
    # Relative lift is the ratio of the two means, minus 1. Separate users, so no covariance.
    ratio, *rest = _ratio(ads.mean, no_ads.mean, ads.mean_variance, no_ads.mean_variance, 0, z)
    relative = Measure(ratio - 1, rest[0], rest[1] - 1, rest[2] - 1)
    return Result(absolute, relative, _warnings(relative, no_ads))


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
    rows = list(rows)
    treatment = [r for r in rows if r.treated and r.predicted]
    control = [r for r in rows if not r.treated and r.predicted]
    t, t_exposed = _all_users(treatment), _exposed_users(treatment)
    c, c_exposed = _all_users(control), _exposed_users(control)
    if not t.n or not c.n:
        raise ValueError("no users with P=1 in one of the two arms")
    exposure = t_exposed.n / t.n - c_exposed.n / c.n
    if exposure <= 0:
        raise ValueError("no extra ad exposure in treatment among users with P=1")
    z = _z(confidence)

    def cov(n: int, sum_ab: float, sum_a: float, sum_b: float) -> float:
        """Covariance of two means over the same n users."""
        return (sum_ab / n - sum_a / n * sum_b / n) / n

    # Every user stays in these groups, but an exposed user's outcome counts as 0.
    t_unreached, c_unreached = _minus(t, t_exposed)._replace(n=t.n), _minus(c, c_exposed)._replace(n=c.n)
    lift, lift_var = t.mean - c.mean, t.mean_variance + c.mean_variance

    arms = ((t, t_exposed, t_unreached), (c, c_exposed, c_unreached))
    exposure_var = sum(cov(g.n, x.n, x.n, x.n) for g, x, _ in arms)
    lift_exposure_cov = sum(cov(g.n, x.sum_y, g.sum_y, x.n) for g, x, _ in arms)
    late, se, *_ = _ratio(lift, exposure, lift_var, exposure_var, lift_exposure_cov, z)

    # What the exposed users would have bought without ads, times the exposure difference.
    baseline = c_unreached.mean - t_unreached.mean
    baseline_var = c_unreached.mean_variance + t_unreached.mean_variance
    # Negative, because unreached treatment users raise the lift but lower the baseline, and control users the reverse.
    lift_baseline_cov = -sum(cov(g.n, u.sum_y2, g.sum_y, u.sum_y) for g, _, u in arms)
    relative = _ratio(lift, baseline, lift_var, baseline_var, lift_baseline_cov, z)

    warnings = _warnings(relative, c)
    if any(r.treated and not r.predicted and r.n_exposed for r in rows):
        warnings += ("some exposed users have P=0: the LATE leaves them out",)
    if exposure < 10 * math.sqrt(exposure_var):
        warnings += ("small exposure difference between arms: the LATE and its intervals may be inaccurate",)
    return Result(Measure(late, se, late - z * se, late + z * se), relative, warnings)


def naive(rows: Iterable[Row], confidence: float = 0.95) -> Result:
    """Exposed vs unexposed users inside the treatment arm. Biased: always warn."""
    treatment = [r for r in rows if r.treated]
    exposed = _exposed_users(treatment)
    result = _compare(exposed, _minus(_all_users(treatment), exposed), confidence)
    return result._replace(warnings=("biased: exposed users often buy more even without ads", *result.warnings))
