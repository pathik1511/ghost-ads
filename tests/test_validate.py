"""Show that the release gates can pass and can fail, using stand-ins that contain no estimator."""

from collections.abc import Iterable
from dataclasses import replace

import numpy as np
import pytest

from ghost_ads.estimators import Measure, Result, Row
from simulator import aggregate, simulate, truth
from simulator.oracle import reference
from simulator.validate import SCENARIOS, Check, Estimator, draw_rows, iv_checks, report, simulation_checks, validate

CONFIG = replace(SCENARIOS["2% purchase rate"], n=100)  # stand-ins ignore the data, so keep it small
SE = 0.01


def stand_in(bias: float = 0.0, claimed_se: float = SE, center: float | None = None) -> Estimator:
    """Ignore the data and draw around the true lift with standard error SE."""
    rng, zero_next = np.random.default_rng(0), iter(range(10**9))

    def estimator(rows: Iterable[Row]) -> Result:
        is_null = next(zero_next) >= RUNS  # simulation_checks runs the true-lift half first, then zero lift
        late = truth(CONFIG).late
        measures = []
        for true in late:
            value = rng.normal((0.0 if is_null else true if center is None else center) + bias, SE)
            measures.append(Measure(value, claimed_se, value - 1.96 * claimed_se, value + 1.96 * claimed_se))
        return Result(measures[0], measures[1])

    return estimator


RUNS = 2_000


def outcome(name: str, estimator: Estimator) -> dict[int, bool]:
    checks = simulation_checks("test", CONFIG, {name: estimator}, runs=RUNS)
    return {gate: all(c.passed for c in checks if c.gate == gate) for gate in {c.gate for c in checks}}


def test_correct_intervals_pass() -> None:
    assert outcome("predicted_ghost_ads", stand_in()) == {2: True, 3: True}


@pytest.mark.parametrize(
    "wrong",
    [stand_in(bias=SE), stand_in(claimed_se=0.8 * SE), stand_in(claimed_se=1.25 * SE)],
    ids=["biased", "standard error too small", "standard error too large"],
)
def test_wrong_intervals_fail(wrong: Estimator) -> None:
    assert outcome("predicted_ghost_ads", wrong) == {2: False, 3: False}


def test_naive_gate_needs_visible_bias() -> None:
    assert outcome("naive", stand_in(center=0.1)) == {4: True}
    assert outcome("naive", stand_in(center=truth(CONFIG).att.absolute)) == {4: False}


@pytest.mark.parametrize(("se_factor", "expected"), [(1.0, True), (1 + 1e-5, False), (float("nan"), False)])
def test_iv_gate_allows_only_rounding_error(se_factor: float, expected: bool) -> None:
    answers = iter([reference(simulate(config, 0), "predicted_ghost_ads") for config in SCENARIOS.values()])

    def copies_linearmodels(rows: Iterable[Row]) -> Result:
        (a, a_se), (r, r_se) = next(answers)
        return Result(Measure(a, a_se * se_factor, 0, 0), Measure(r, r_se * se_factor, 0, 0))

    assert all(check.passed for check in iv_checks(copies_linearmodels, seeds=[0])) == expected


def test_unwritten_estimators_fail_every_gate(capsys: pytest.CaptureFixture[str]) -> None:
    def unwritten(rows: Iterable[Row]) -> Result:
        raise NotImplementedError

    checks = validate(dict.fromkeys(["itt", "ghost_ads", "predicted_ghost_ads", "naive"], unwritten))
    assert not report(checks)
    output = capsys.readouterr().out
    assert "0 of 4 gates passed" in output
    assert "not written yet" in output


def test_report_passes_only_when_every_gate_passes() -> None:
    passing = [Check(gate, "x", True, "") for gate in (1, 2, 3, 4)]
    assert report(passing)
    assert not report(passing[:3])
    assert not report([*passing, Check(2, "y", False, "")])
    assert report([*passing, Check(2, "y", False, "", counts=False)])
    assert not report([*passing[:3], Check(4, "y", True, "", counts=False)])


def test_large_tests_are_built_from_independent_pieces() -> None:
    config = replace(CONFIG, n=200_000)
    rows = draw_rows(config, 3)
    assert sum(row.n for row in rows) == 200_000
    assert len(set(rows)) == len(rows) == 4 * len(aggregate(simulate(replace(config, n=50_000), 0)))
