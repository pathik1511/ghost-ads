import math
from dataclasses import replace
from statistics import NormalDist

import numpy as np
import pytest

from ghost_ads.estimators import Result, Row, ghost_ads, itt, naive, predicted_ghost_ads, psa
from simulator import Config, aggregate, simulate
from simulator.oracle import reference, relative_lift_t

ESTIMATORS = {"itt": itt, "ghost_ads": ghost_ads, "predicted_ghost_ads": predicted_ghost_ads, "naive": naive}


def purchases(treated: bool, predicted: bool, ghost: bool, n: int, y: int, n_exposed: int = 0, xy: int = 0) -> Row:
    """A row with a yes/no outcome, where y squared equals y."""
    return Row(treated, predicted, ghost, 0, n, y, y, n_exposed, xy, xy)


ROWS = [
    purchases(True, True, False, n=1000, y=90, n_exposed=800, xy=80),
    purchases(True, False, False, n=4000, y=65, n_exposed=100, xy=5),
    purchases(False, True, True, n=800, y=56),
    purchases(False, True, False, n=200, y=10),
    purchases(False, False, True, n=100, y=4),
    purchases(False, False, False, n=3900, y=60),
]


@pytest.mark.parametrize(
    ("name", "absolute", "relative"),
    [
        ("itt", 0.005, 5 / 26),  # 155/5000 vs 130/5000
        ("ghost_ads", 25 / 900, 25 / 60),  # 85/900 vs 60/900
        ("predicted_ghost_ads", 0.03, 3 / 7),  # (0.090 - 0.066) / 0.8, against 0.10 - 0.03 without ads
        ("naive", 85 / 900 - 70 / 4100, (85 / 900) / (70 / 4100) - 1),
    ],
)
def test_lift_by_hand(name: str, absolute: float, relative: float) -> None:
    result = ESTIMATORS[name](ROWS)
    assert result.absolute.value == pytest.approx(absolute)
    assert result.relative.value == pytest.approx(relative)


@pytest.mark.parametrize("mean_spend", [None, 40.0])
@pytest.mark.parametrize("name", ESTIMATORS)
def test_matches_linearmodels(name: str, mean_spend: float | None) -> None:
    users = simulate(Config(n=50_000, mean_spend=mean_spend, ghost_false=(0.01, 0.01)), seed=1)
    result, expected = ESTIMATORS[name](aggregate(users)), reference(users, name)
    assert result.absolute[:2] == pytest.approx(expected.absolute, rel=1e-9)
    assert result.relative[:2] == pytest.approx(expected.relative, rel=1e-9)


def test_late_divides_by_the_difference_in_exposure_rates() -> None:
    users = simulate(Config(n=50_000, mean_spend=40.0), seed=2)
    leaked = users.exposed | (~users.treated & users.would_expose & (np.arange(users.y.size) % 5 == 0))
    users = replace(users, exposed=leaked)  # some control users saw the ad
    result, expected = predicted_ghost_ads(aggregate(users)), reference(users, "predicted_ghost_ads")
    assert result.absolute[:2] == pytest.approx(expected.absolute, rel=1e-9)
    assert result.relative[:2] == pytest.approx(expected.relative, rel=1e-9)


@pytest.mark.parametrize("name", ESTIMATORS)
@pytest.mark.parametrize("confidence", [0.95, 0.8])
def test_absolute_interval_uses_the_requested_confidence(name: str, confidence: float) -> None:
    result: Result = ESTIMATORS[name](ROWS, confidence)
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    value, se, low, high = result.absolute
    assert se > 0
    assert (low, high) == pytest.approx((value - z * se, value + z * se))


@pytest.mark.parametrize("name", ESTIMATORS)
@pytest.mark.parametrize("confidence", [0.95, 0.8])
def test_relative_interval_is_fieller(name: str, confidence: float) -> None:
    """Each end is the relative lift that the data only just fails to reject."""
    users = simulate(Config(n=50_000, mean_spend=40.0), seed=3)
    relative = ESTIMATORS[name](aggregate(users), confidence).relative
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    assert relative.low < relative.value < relative.high
    assert relative_lift_t(users, name, relative.low) == pytest.approx(z, rel=1e-6)
    assert relative_lift_t(users, name, relative.high) == pytest.approx(-z, rel=1e-6)


def sparse(control_purchases: int) -> list[Row]:
    """Treatment has 10 purchases from 1,000 users, 9 of them from the 800 exposed."""
    return [
        purchases(True, True, False, n=1000, y=10, n_exposed=800, xy=9),
        purchases(False, True, True, n=1000, y=control_purchases),
    ]


WITH_CONTROL = ["itt", "ghost_ads", "predicted_ghost_ads"]


@pytest.mark.parametrize("name", WITH_CONTROL)
def test_relative_interval_is_unbounded_when_baseline_could_be_zero(name: str) -> None:
    result = ESTIMATORS[name](sparse(control_purchases=3))
    assert math.isfinite(result.relative.value)
    assert result.relative[2:] == (-math.inf, math.inf)
    assert any("unbounded" in warning for warning in result.warnings)
    assert all(map(math.isfinite, result.absolute))


@pytest.mark.parametrize("name", WITH_CONTROL)
def test_relative_lift_is_nan_when_baseline_is_not_positive(name: str) -> None:
    result = ESTIMATORS[name](sparse(control_purchases=0))
    assert math.isnan(result.relative.value)
    assert math.isnan(result.relative.se)
    assert result.relative[2:] == (-math.inf, math.inf)
    assert any("unbounded" in warning for warning in result.warnings)
    assert all(map(math.isfinite, result.absolute))


@pytest.mark.parametrize("name", WITH_CONTROL)
@pytest.mark.parametrize(("buyers", "warns"), [(49, True), (50, False)])
@pytest.mark.parametrize("spend", [1.0, 40.0])
def test_warns_below_50_effective_purchases(name: str, buyers: int, warns: bool, spend: float) -> None:
    """Effective purchases = sum_y**2 / sum_y2 in the comparison group (for the LATE, control users with P=1).

    This equals the number of purchases for a yes/no outcome. For spend it is lower when a few buyers dominate.
    With a control arm a tenth of the test, 95% intervals missed a zero lift 5.3% of the time at 50, and 6.7% at 10.
    """
    control = Row(False, True, True, 0, 10_000, buyers * spend, buyers * spend**2, 0, 0, 0)
    treatment = Row(True, True, False, 0, 10_000, 90 * spend, 90 * spend**2, 9_000, 85 * spend, 85 * spend**2)
    result = ESTIMATORS[name]([treatment, control])
    assert any("few purchases" in warning for warning in result.warnings) == warns


@pytest.mark.parametrize("name", WITH_CONTROL)
def test_one_big_spender_triggers_the_few_purchases_warning(name: str) -> None:
    control = Row(False, True, True, 0, 10_000, 99 * 1 + 1_000, 99 * 1 + 1_000**2, 0, 0, 0)  # 100 buyers
    treatment = Row(True, True, False, 0, 10_000, 900, 90_000, 9_000, 850, 85_000)
    assert any("few purchases" in warning for warning in ESTIMATORS[name]([treatment, control]).warnings)


def test_psa_is_the_ghost_ads_comparison() -> None:
    assert psa(ROWS)[:2] == ghost_ads(ROWS)[:2]


def test_warnings() -> None:
    assert naive(ROWS).warnings
    assert predicted_ghost_ads(ROWS).warnings  # 100 exposed users have P=0
    fully_predicted = [row for row in ROWS if row.predicted]
    assert not predicted_ghost_ads(fully_predicted).warnings


@pytest.mark.parametrize(("exposed", "warns"), [(90, True), (110, False)])
def test_late_warns_when_exposure_difference_is_below_10_standard_errors(exposed: int, warns: bool) -> None:
    """90 of 10,000 is 9.5 standard errors above zero and 110 is 10.5.

    In simulations with 10 or more, 95% intervals missed the truth 4% to 5% of the time. At 2 or 3, they missed 0% to 1%
    (far too wide), or up to 9% when control users also saw ads and exposed users bought far more.
    """
    rows = [
        purchases(True, True, False, n=10_000, y=300, n_exposed=exposed, xy=10),
        purchases(False, True, False, n=10_000, y=300),
    ]
    assert any("small exposure" in warning for warning in predicted_ghost_ads(rows).warnings) == warns


@pytest.mark.parametrize("name", ESTIMATORS)
def test_empty_comparison_group_is_rejected(name: str) -> None:
    with pytest.raises(ValueError, match="no "):
        ESTIMATORS[name]([ROWS[2]] if name == "naive" else [row for row in ROWS if row.treated])
