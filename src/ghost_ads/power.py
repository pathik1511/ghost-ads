"""Power and sample-size calculations."""

import math
from statistics import NormalDist
from typing import NamedTuple


class Outcome(NamedTuple):
    """Outcome per user without ads. For yes/no purchases use `purchase_rate`."""

    mean: float
    sd: float


class SampleSizes(NamedTuple):
    """Total users to assign, both arms together, including users who will never be exposed."""

    itt: int
    ghost_ads: int


def purchase_rate(rate: float) -> Outcome:
    return Outcome(rate, math.sqrt(rate * (1 - rate)))


def users_needed(
    exposed: Outcome,
    unexposed: Outcome,
    exposure_rate: float,
    relative_lift: float,
    treat_share: float = 0.5,
    power: float = 0.8,
    confidence: float = 0.95,
) -> SampleSizes:
    """Users needed to detect `relative_lift` among exposed users with a two-sided test of absolute lift.

    `exposed` describes users who would see the ad if treated, and `unexposed` everyone else, both without ads.
    Ads are assumed to create more purchases of the usual size, not bigger ones.
    Ghost ads sizes assume an accurate ghost log.
    """
    if not (0 < exposure_rate <= 1 and 0 < treat_share < 1 and 0 < power < 1 and 0 < confidence < 1):
        raise ValueError("exposure_rate, treat_share, power and confidence must be between 0 and 1")
    if exposed.mean <= 0 or relative_lift <= -1 or relative_lift == 0:
        raise ValueError("need a positive exposed mean and a relative lift above -1 that is not 0")

    def moments(outcome: Outcome, growth: float = 1) -> tuple[float, float]:
        """Mean of Y and of Y squared, after purchases grow by this factor."""
        return outcome.mean * growth, (outcome.sd**2 + outcome.mean**2) * growth

    def mix(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
        e = exposure_rate
        return e * a[0] + (1 - e) * b[0], e * a[1] + (1 - e) * b[1]

    def users(with_ads: tuple[float, float], without_ads: tuple[float, float]) -> float:
        """Users to compare, from each side's mean and mean square."""
        (m1, s1), (m0, s0) = with_ads, without_ads
        variance = (s1 - m1**2) / treat_share + (s0 - m0**2) / (1 - treat_share)
        z = NormalDist().inv_cdf((1 + confidence) / 2) + NormalDist().inv_cdf(power)
        return z**2 * variance / (m1 - m0) ** 2

    lifted, baseline, others = moments(exposed, 1 + relative_lift), moments(exposed), moments(unexposed)
    return SampleSizes(
        itt=math.ceil(users(mix(lifted, others), mix(baseline, others))),
        ghost_ads=math.ceil(users(lifted, baseline) / exposure_rate),
    )
