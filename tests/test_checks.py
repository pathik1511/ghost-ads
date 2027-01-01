import math
from dataclasses import replace

import numpy as np
import pytest

from ghost_ads.checks import Checks, check
from ghost_ads.estimators import Row
from simulator import Config, aggregate, simulate


def customers(treated: bool, predicted: bool, n: int, n_exposed: int = 0) -> Row:
    return Row(treated, predicted, False, 0, n, 0, 0, n_exposed, 0, 0)


HEALTHY = [
    customers(True, True, n=1000, n_exposed=900),
    customers(True, False, n=4000, n_exposed=100),
    customers(False, True, n=1000),
    customers(False, False, n=4000),
]


def test_rates_by_hand() -> None:
    result = check(HEALTHY, treat_share=0.5)
    assert result.sample_ratio_p == result.predicted_sample_ratio_p == pytest.approx(1)
    assert result.over_prediction == pytest.approx(0.1)  # 100 of 1,000 predicted customers saw nothing
    assert result.under_prediction == pytest.approx(0.1)  # 100 of 1,000 exposed customers were not predicted
    assert result.control_exposed == 0
    assert result.warnings == ()


def test_sample_ratio_p_by_hand() -> None:
    rows = [customers(True, False, 5_100), customers(False, False, 4_900)]  # 2 standard errors from 5,000
    assert check(rows, 0.5).sample_ratio_p == pytest.approx(0.0455, abs=1e-4)
    planned = [customers(True, False, 9_000), customers(False, False, 1_000)]
    assert check(planned, 0.9).sample_ratio_p == pytest.approx(1)


def test_mismatch_overall_and_among_predicted_are_separate() -> None:
    uneven = check([*HEALTHY, customers(True, False, n=1000)], 0.5)
    assert ["among P=1" in warning for warning in uneven.warnings] == [False]
    moved = [HEALTHY[0], HEALTHY[1], customers(False, True, n=800), customers(False, False, n=4200)]
    assert ["among P=1" in warning for warning in check(moved, 0.5).warnings] == [True]


def test_ghost_log_must_match_exposed_treatment() -> None:
    def with_ghosts(n: int) -> Checks:
        ghosts = Row(False, False, True, 0, n, 0, 0, 0, 0, 0)
        return check([*HEALTHY[:3], ghosts, customers(False, False, 4000 - n)], 0.5)

    assert with_ghosts(1000).ghost_sample_ratio_p == pytest.approx(1)  # 1,000 exposed, 1,000 ghost-exposed
    assert with_ghosts(1000).warnings == ()
    assert ["ghost log" in warning for warning in with_ghosts(800).warnings] == [True]  # 200 never logged
    assert ["ghost log" in warning for warning in with_ghosts(1200).warnings] == [True]  # 200 logged by mistake
    assert math.isnan(check(HEALTHY, 0.5).ghost_sample_ratio_p)  # no ghost log at all


def test_ads_shown_to_control_users() -> None:
    result = check([*HEALTHY[:3], customers(False, False, n=4000, n_exposed=50)], 0.5)
    assert result.control_exposed == pytest.approx(0.01)
    assert any("control users saw the ad" in warning for warning in result.warnings)


def test_rates_match_user_data() -> None:
    users = simulate(Config(n=100_000, treat_share=0.7, under_prediction=(0.05, 0.5)), seed=1)
    result, t = check(aggregate(users), 0.7), users.treated
    assert result.over_prediction == pytest.approx(1 - users.exposed[t & users.predicted].mean())
    assert result.under_prediction == pytest.approx(1 - users.predicted[users.exposed].mean())
    assert result.warnings == ()


def test_healthy_tests_rarely_fail_and_small_assignment_bugs_are_caught() -> None:
    config = Config(n=20_000)
    p_values = [check(aggregate(simulate(config, seed)), 0.5)[:3] for seed in range(1_000)]
    for p in np.array(p_values).T:
        assert (p < 0.05).mean() == pytest.approx(0.05, abs=0.021)  # 3 random errors
    users = simulate(replace(config, n=200_000), 0)
    lost = ~users.treated & users.predicted & (np.arange(users.y.size) % 10 == 0)  # 10% of these are never logged
    kept = replace(users, **{name: getattr(users, name)[~lost] for name in vars(users)})
    assert check(aggregate(kept), 0.5).predicted_sample_ratio_p < 0.001


def test_missing_groups_give_nan_and_bad_share_is_rejected() -> None:
    result = check([customers(True, False, 100), customers(False, False, 100)], 0.5)
    assert math.isnan(result.predicted_sample_ratio_p)
    assert math.isnan(result.over_prediction)
    assert math.isnan(result.under_prediction)
    assert result.warnings == ()
    with pytest.raises(ValueError, match="treat_share"):
        check(HEALTHY, 50)
