"""Lift estimators.

T = assignment, P = predicted exposure, G = ghost exposure, X = actual exposure, Y = outcome.
Every estimator pools the rows it needs, so splitting rows by stratum never changes a result.
Variances divide by n, not n - 1. Confidence intervals are estimate +/- z * standard error.
"""

from collections.abc import Iterable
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


def itt(rows: Iterable[Row], confidence: float = 0.95) -> Result:
    """All treatment users vs all control users."""
    raise NotImplementedError


def psa(rows: Iterable[Row], confidence: float = 0.95) -> Result:
    """Exposed treatment users vs control users shown the PSA (G=1)."""
    raise NotImplementedError


def ghost_ads(rows: Iterable[Row], confidence: float = 0.95) -> Result:
    """Exposed treatment users vs ghost-exposed control users (G=1)."""
    raise NotImplementedError


def predicted_ghost_ads(rows: Iterable[Row], confidence: float = 0.95) -> Result:
    """LATE among P=1: difference in mean Y divided by difference in exposure rate.

    Warn when some exposed treatment users have P=0, because the LATE leaves them out.
    """
    raise NotImplementedError


def naive(rows: Iterable[Row], confidence: float = 0.95) -> Result:
    """Exposed vs unexposed users inside the treatment arm. Biased: always warn."""
    raise NotImplementedError
