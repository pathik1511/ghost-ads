"""Experiment validity checks."""

import math
from collections.abc import Iterable
from statistics import NormalDist
from typing import NamedTuple

from ghost_ads.estimators import Row

SRM_ALPHA = 0.001  # a healthy test is flagged once in 1,000 times per check


class Checks(NamedTuple):
    """Rates are nan when no user could show the problem, such as no treatment users with P=1."""

    sample_ratio_p: float  # chance of a split at least this uneven if assignment works as planned
    predicted_sample_ratio_p: float  # the same among P=1
    ghost_sample_ratio_p: float  # the same for exposed treatment vs G=1 control, or nan without a ghost log
    over_prediction: float  # treatment users with P=1 who were not exposed
    under_prediction: float  # exposed treatment users who had P=0
    control_exposed: float  # control users who saw the ad
    warnings: tuple[str, ...]


def check(rows: Iterable[Row], treat_share: float) -> Checks:
    """Check a test that planned to put `treat_share` of users in treatment.

    Prediction errors are measured in treatment only. Control users are never exposed, so their rows cannot show them.
    In a PSA test, exposure must mean the advertiser's ad and not the PSA, or every PSA user looks like a leak.
    """
    if not 0 < treat_share < 1:
        raise ValueError("treat_share must be between 0 and 1")
    rows = list(rows)
    treatment, control = [r for r in rows if r.treated], [r for r in rows if not r.treated]
    exposed = sum(r.n_exposed for r in treatment)
    predicted = sum(r.n for r in treatment if r.predicted)
    hits = sum(r.n_exposed for r in treatment if r.predicted)
    leaked = sum(r.n_exposed for r in control)
    ghosts = sum(r.n for r in control if r.ghost)
    p_all = _sample_ratio_p(sum(r.n for r in treatment), sum(r.n for r in control), treat_share)
    p_predicted = _sample_ratio_p(predicted, sum(r.n for r in control if r.predicted), treat_share)
    p_ghost = _sample_ratio_p(exposed, ghosts, treat_share) if ghosts else math.nan

    warnings = []
    if p_all < SRM_ALPHA:
        warnings.append("sample ratio mismatch: arms are not the planned sizes, so do not trust any lift estimate")
    if p_predicted < SRM_ALPHA:
        warnings.append("sample ratio mismatch among P=1: prediction may depend on assignment, so distrust the LATE")
    if p_ghost < SRM_ALPHA:
        warnings.append("sample ratio mismatch between exposed and ghost-exposed: the ghost log may be wrong")
    if leaked:
        warnings.append("control users saw the ad: ITT lift is diluted, and only the LATE corrects for it")
    return Checks(
        p_all,
        p_predicted,
        p_ghost,
        _share(predicted - hits, predicted),
        _share(exposed - hits, exposed),
        _share(leaked, sum(r.n for r in control)),
        tuple(warnings),
    )


def _share(part: int, whole: int) -> float:
    return part / whole if whole else math.nan


def _sample_ratio_p(treatment: int, control: int, treat_share: float) -> float:
    n = treatment + control
    if not n:
        return math.nan
    gap = treatment - n * treat_share
    return 2 * NormalDist().cdf(-abs(gap) / math.sqrt(n * treat_share * (1 - treat_share)))
