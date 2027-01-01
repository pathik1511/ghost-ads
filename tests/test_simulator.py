from dataclasses import replace

import numpy as np
import pytest

from simulator import Config, Lift, Trait, Users, aggregate, simulate, truth
from simulator.simulate import Bools

BIG = Config(n=2_000_000, exposure_rate=0.3, baseline_rate=0.1, relative_lift=0.3)
NO_TRAIT = Trait(0.5, 1.0, 1.0)


def z_gap(users: Users, a: Bools, b: Bools, expected: float = 0.0) -> float:
    """Standard errors between mean(Y|a) - mean(Y|b) and its expected value."""
    ya, yb = users.y[a], users.y[b]
    return float((ya.mean() - yb.mean() - expected) / np.sqrt(ya.var() / ya.size + yb.var() / yb.size))


@pytest.mark.parametrize("mean_spend", [None, 40.0])
def test_truth_matches_simulated_outcomes(mean_spend: float | None) -> None:
    config = replace(BIG, mean_spend=mean_spend, under_prediction=(0.05, 0.6))
    users, true = simulate(config, seed=1), truth(config)
    t, would, p = users.treated, users.would_expose, users.predicted
    assert abs(z_gap(users, t, ~t, true.itt.absolute)) < 4
    assert abs(z_gap(users, t & would, ~t & would, true.att.absolute)) < 4
    assert abs(z_gap(users, t & would & p, ~t & would & p, true.late.absolute)) < 4
    assert true.late.absolute < 0.95 * true.att.absolute  # high-intent users are missed more often


def test_truth_by_hand() -> None:
    config = Config(exposure_rate=0.2, baseline_rate=0.05, relative_lift=0.1, observed=NO_TRAIT, hidden=NO_TRAIT)
    true = truth(config)
    assert true.itt == pytest.approx(Lift(0.001, 0.02))
    assert true.att == pytest.approx(Lift(0.005, 0.1))
    assert true.late == pytest.approx(Lift(0.005, 0.1))


def test_zero_lift_is_exactly_zero() -> None:
    assert all(lift == (0, 0) for lift in truth(replace(BIG, relative_lift=0.0)))


def test_selection_bias_comes_from_traits() -> None:
    biased = simulate(BIG, seed=2)
    assert z_gap(biased, ~biased.treated & biased.would_expose, ~biased.treated & ~biased.would_expose) > 50
    clean = simulate(replace(BIG, observed=NO_TRAIT, hidden=NO_TRAIT), seed=2)
    assert abs(z_gap(clean, ~clean.treated & clean.would_expose, ~clean.treated & ~clean.would_expose)) < 4


def test_average_rates_and_logging_errors() -> None:
    config = replace(
        BIG, over_prediction=(0.05, 0.1), under_prediction=(0.2, 0.3), ghost_false=(0.01, 0.02), ghost_missed=(0.1, 0.4)
    )
    users = simulate(config, seed=3)
    control, would = ~users.treated, users.would_expose
    assert would.mean() == pytest.approx(0.3, abs=0.002)
    assert users.y[control].mean() == pytest.approx(0.1, abs=0.002)
    for h in (0, 1):
        group = users.hidden == h
        assert users.predicted[group & ~would].mean() == pytest.approx(config.over_prediction[h], abs=0.005)
        assert users.predicted[group & would].mean() == pytest.approx(1 - config.under_prediction[h], abs=0.005)
        assert users.ghost[group & control & ~would].mean() == pytest.approx(config.ghost_false[h], abs=0.005)
        assert users.ghost[group & control & would].mean() == pytest.approx(1 - config.ghost_missed[h], abs=0.005)


def test_missed_ghost_logs_bias_only_when_related_to_intent() -> None:
    def gap(missed: tuple[float, float]) -> float:
        users = simulate(replace(BIG, ghost_missed=missed), seed=4)
        return z_gap(users, users.ghost, ~users.treated & users.would_expose & ~users.ghost)

    assert abs(gap((0.3, 0.3))) < 4
    assert gap((0.1, 0.6)) < -20


def test_control_never_exposed_and_treatment_never_ghost() -> None:
    users = simulate(replace(BIG, ghost_false=(0.1, 0.1)), seed=5)
    assert not (users.exposed & ~users.treated).any()
    assert not (users.ghost & users.treated).any()
    assert (users.exposed == (users.treated & users.would_expose)).all()


def test_aggregate_matches_user_data() -> None:
    users = simulate(Config(n=20_000, mean_spend=40.0, ghost_false=(0.1, 0.1)), seed=6)
    rows = aggregate(users)
    assert len(rows) == 12  # control: P x G x stratum = 8; treatment has no G: 4
    assert sum(row.n for row in rows) == 20_000
    for row in rows:
        mask = (users.treated == row.treated) & (users.predicted == row.predicted)
        mask &= (users.ghost == row.ghost) & (users.stratum == row.stratum)
        y, exposed_y = users.y[mask], users.y[mask & users.exposed]
        assert (row.n, row.n_exposed) == (y.size, exposed_y.size)
        assert row[5:7] == pytest.approx((y.sum(), (y**2).sum()))
        assert row[8:] == pytest.approx((exposed_y.sum(), (exposed_y**2).sum()))


def test_seed_controls_the_data() -> None:
    config = Config(n=1_000)
    assert aggregate(simulate(config, 7)) == aggregate(simulate(config, 7))
    assert aggregate(simulate(config, 7)) != aggregate(simulate(config, 8))


@pytest.mark.parametrize("bad", [{"exposure_rate": 0.9}, {"relative_lift": -1.5}, {"ghost_missed": (0.0, 1.2)}])
def test_impossible_rates_are_rejected(bad: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="every rate"):
        replace(Config(), **bad)  # type: ignore[arg-type]
