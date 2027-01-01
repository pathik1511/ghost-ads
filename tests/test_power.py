import math
from dataclasses import replace

import numpy as np
import pytest

from ghost_ads.estimators import ghost_ads, itt
from ghost_ads.power import Outcome, SampleSizes, purchase_rate, users_needed
from simulator import Config, aggregate, simulate

RUNS = 1_000
RANDOM_ERROR = math.sqrt(0.8 * 0.2 / RUNS)


def planned(config: Config) -> SampleSizes:
    """Sample sizes for a simulator config, from its true exposed and unexposed outcomes."""
    exposure, baseline = config.cell_rates()

    def outcome(weights: np.ndarray) -> Outcome:
        rate = float((weights * baseline).sum() / weights.sum())
        if config.mean_spend is None:
            return purchase_rate(rate)
        mean = rate * config.mean_spend
        return Outcome(mean, math.sqrt(rate * config.mean_spend**2 * math.e - mean**2))  # log-normal: E[s^2] = e

    shares = config.cell_shares()
    return users_needed(
        outcome(shares * exposure),
        outcome(shares * (1 - exposure)),
        config.exposure_rate,
        config.relative_lift,
        config.treat_share,
    )


def test_equal_outcomes_make_itt_cost_about_one_over_exposure_rate() -> None:
    sizes = users_needed(purchase_rate(0.02), purchase_rate(0.02), exposure_rate=0.2, relative_lift=0.01)
    assert sizes.itt / sizes.ghost_ads == pytest.approx(5, rel=0.01)


def test_higher_exposed_baseline_shrinks_the_ghost_ads_gain() -> None:
    sizes = users_needed(purchase_rate(0.04), purchase_rate(0.01), exposure_rate=0.2, relative_lift=0.01)
    assert sizes.itt / sizes.ghost_ads == pytest.approx(2.05, rel=0.01)  # not 5


def test_ghost_ads_size_by_hand() -> None:
    # 10% vs 15% with 80% power needs the textbook 683 exposed users per arm, so 5 times that at 20% exposure
    sizes = users_needed(purchase_rate(0.10), purchase_rate(0.05), exposure_rate=0.2, relative_lift=0.5)
    assert sizes.ghost_ads == pytest.approx(2 * 683 * 5, rel=0.003)


def test_everyone_exposed_makes_the_two_equal() -> None:
    sizes = users_needed(purchase_rate(0.05), purchase_rate(0.05), exposure_rate=1, relative_lift=0.2)
    assert sizes.itt == sizes.ghost_ads


@pytest.mark.parametrize(
    "config",
    [
        Config(baseline_rate=0.1, exposure_rate=0.3, relative_lift=0.4),
        Config(baseline_rate=0.1, exposure_rate=0.3, relative_lift=0.4, treat_share=0.8),
        Config(baseline_rate=0.1, exposure_rate=0.3, relative_lift=0.5, mean_spend=40.0),
    ],
    ids=["even split", "80/20 split", "spend"],
)
def test_simulated_power_is_80_percent(config: Config) -> None:
    sizes = planned(config)
    assert sizes.ghost_ads < sizes.itt
    for estimator, n in ((itt, sizes.itt), (ghost_ads, sizes.ghost_ads)):
        results = (estimator(aggregate(simulate(replace(config, n=n), seed))) for seed in range(RUNS))
        found = sum(result.absolute.low > 0 for result in results)
        assert found / RUNS == pytest.approx(0.8, abs=3 * RANDOM_ERROR)


@pytest.mark.parametrize("bad", [{"exposure_rate": 0}, {"relative_lift": 0}, {"treat_share": 1}, {"power": 80}])
def test_bad_inputs_are_rejected(bad: dict[str, float]) -> None:
    inputs = {"exposure_rate": 0.2, "relative_lift": 0.1} | bad
    with pytest.raises(ValueError, match="between 0 and 1|relative lift"):
        users_needed(purchase_rate(0.02), purchase_rate(0.01), **inputs)
