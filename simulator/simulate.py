"""Simulate user-level holdout tests, their SQL-style totals, and the exact true lift.

Each user has two yes/no traits. `observed` is known before the campaign and is
the stratum. `hidden` is never logged. A trait that raises both exposure and
purchases creates selection bias.
"""

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

Bools = NDArray[np.bool_]
Floats = NDArray[np.float64]
ByIntent = tuple[float, float]  # rate for users with (low, high) hidden intent


class Trait(NamedTuple):
    share: float  # share of users with the trait
    exposure_ratio: float  # how many times likelier they are to be exposed
    baseline_ratio: float  # how many times likelier they are to buy without ads


@dataclass(frozen=True)
class Config:
    n: int = 100_000
    treat_share: float = 0.5
    exposure_rate: float = 0.2  # average over all users, if everyone were treated
    baseline_rate: float = 0.02  # average purchase rate without ads
    relative_lift: float = 0.1  # exposure multiplies a user's purchase rate by 1 + this
    mean_spend: float | None = None  # None: Y is 0/1. Otherwise Y is log-normal spend per buyer
    observed: Trait = Trait(0.5, 1.5, 1.5)
    hidden: Trait = Trait(0.3, 3.0, 3.0)
    over_prediction: ByIntent = (0.05, 0.05)  # P(P=1 | would not be exposed)
    under_prediction: ByIntent = (0.1, 0.1)  # P(P=0 | would be exposed)
    ghost_false: ByIntent = (0.0, 0.0)  # P(G=1 | control, would not be exposed)
    ghost_missed: ByIntent = (0.0, 0.0)  # P(G=0 | control, would be exposed)

    def __post_init__(self) -> None:
        exposure, baseline = self.cell_rates()
        rates = [self.treat_share, self.observed.share, self.hidden.share, *exposure.flat, *baseline.flat]
        rates += [*(baseline * (1 + self.relative_lift)).flat]
        rates += [*self.over_prediction, *self.under_prediction, *self.ghost_false, *self.ghost_missed]
        if not all(0 <= rate <= 1 for rate in rates):
            raise ValueError("every rate must be in [0, 1], including after trait ratios and lift are applied")

    def cell_rates(self) -> tuple[Floats, Floats]:
        """Exposure and baseline purchase rates, indexed by [observed, hidden]."""

        def spread(average: float, observed_ratio: float, hidden_ratio: float) -> Floats:
            relative = np.outer([1.0, observed_ratio], [1.0, hidden_ratio])
            return average * relative / float((self.cell_shares() * relative).sum())

        return (
            spread(self.exposure_rate, self.observed.exposure_ratio, self.hidden.exposure_ratio),
            spread(self.baseline_rate, self.observed.baseline_ratio, self.hidden.baseline_ratio),
        )

    def cell_shares(self) -> Floats:
        """Share of users in each [observed, hidden] cell."""
        s, h = self.observed.share, self.hidden.share
        return np.outer([1 - s, s], [1 - h, h])


class Lift(NamedTuple):
    absolute: float
    relative: float


class Truth(NamedTuple):
    itt: Lift  # all assigned users
    att: Lift  # users who would be exposed if treated
    late: Lift  # the same users, but only those with P=1


@dataclass(frozen=True)
class Users:
    """One entry per user. `hidden` and `would_expose` are never available in real data."""

    stratum: NDArray[np.int64]
    treated: Bools  # T
    predicted: Bools  # P, set without looking at T
    ghost: Bools  # G, logged for control users only
    exposed: Bools  # X, always false for control users
    y: Floats
    hidden: NDArray[np.int64]
    would_expose: Bools


class Row(NamedTuple):
    treated: bool
    predicted: bool
    ghost: bool
    stratum: int
    n: int
    sum_y: float
    sum_y2: float
    n_exposed: int
    sum_xy: float
    sum_xy2: float


def truth(config: Config) -> Truth:
    """Exact population lift, computed from the configured rates and not from a sample."""
    exposure, baseline = config.cell_rates()
    shares = config.cell_shares()
    value = 1.0 if config.mean_spend is None else config.mean_spend

    def lift(weights: Floats, effect: Floats) -> Lift:
        absolute = value * float((weights * effect).sum() / weights.sum())
        return Lift(absolute, absolute / (value * float((weights * baseline).sum() / weights.sum())))

    effect = baseline * config.relative_lift
    exposed = shares * exposure
    return Truth(
        itt=lift(shares, exposure * effect),
        att=lift(exposed, effect),
        late=lift(exposed * (1 - np.array(config.under_prediction)), effect),
    )


def simulate(config: Config, seed: int) -> Users:
    rng = np.random.default_rng(seed)

    def draw(probability: float | Floats) -> Bools:
        return rng.random(config.n) < probability

    def record(event: Bools, false: ByIntent, missed: ByIntent) -> Bools:
        """A noisy log of `event`."""
        return draw(np.where(event, 1 - np.array(missed)[hidden], np.array(false)[hidden]))

    exposure, baseline = config.cell_rates()
    stratum = draw(config.observed.share).astype(np.int64)
    hidden = draw(config.hidden.share).astype(np.int64)
    treated = draw(config.treat_share)
    would_expose = draw(exposure[stratum, hidden])
    exposed = treated & would_expose
    y = draw(baseline[stratum, hidden] * (1 + config.relative_lift * exposed)).astype(np.float64)
    if config.mean_spend is not None:
        y *= config.mean_spend * rng.lognormal(-0.5, 1.0, config.n)  # this log-normal has mean 1
    return Users(
        stratum=stratum,
        treated=treated,
        predicted=record(would_expose, config.over_prediction, config.under_prediction),
        ghost=~treated & record(would_expose, config.ghost_false, config.ghost_missed),
        exposed=exposed,
        y=y,
        hidden=hidden,
        would_expose=would_expose,
    )


def aggregate(users: Users) -> list[Row]:
    """Reduce users to the totals SQL would return: one row per arm, P, G and stratum."""
    key = users.treated * 8 + users.predicted * 4 + users.ghost * 2 + users.stratum
    x, y = users.exposed, users.y
    n, n_exposed = np.bincount(key, minlength=16), np.bincount(key[x], minlength=16)
    sums = [np.bincount(key, weights, minlength=16) for weights in (y, y * y, x * y, x * y * y)]
    return [
        Row(
            bool(k & 8), bool(k & 4), bool(k & 2), k & 1,
            int(n[k]), float(sums[0][k]), float(sums[1][k]),
            int(n_exposed[k]), float(sums[2][k]), float(sums[3][k]),
        )
        for k in range(16)
        if n[k]
    ]  # fmt: skip
