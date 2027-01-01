"""Release gates for v0.1. Run with: python -m simulator.validate

Every pass rule is fixed here, before the package's estimators exist. Do not loosen one to make a gate pass.
Two rules changed after a trial run. The 0.1% scenario grew from 200,000 to 1,000,000 users, because the smaller one
has only about 20 purchases in the LATE's control group; it is still reported, but does not count. Gate 4 no longer
looks at the naive intervals, because how often they miss depends on sample size and not only on bias.
"""

import math
import os
import sys
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import partial
from typing import NamedTuple

import numpy as np

from ghost_ads import estimators
from ghost_ads.estimators import Result, Row
from simulator.oracle import reference
from simulator.simulate import Bools, Config, Floats, Lift, aggregate, simulate, truth

Estimator = Callable[[Iterable[Row]], Result]
Estimators = Mapping[str, Estimator]
Mapper = Callable[[Callable[[range], Floats], list[range]], Iterable[Floats]]  # map, or a process pool's map

RUNS = 4_000
IV_TOLERANCE = 1e-9  # relative. The two formulas are algebraically equal, so only rounding error is allowed
BAND_IN_SE = 3.0  # a rate passes within 3 random errors of its target: about 1 point for 95% over 4,000 runs
NAIVE_MIN_RATIO = 1.5  # visible bias: the naive lift averages at least 1.5 times the true lift
PIECE = 50_000  # users simulated at once

ESTIMATORS: Estimators = {
    "itt": estimators.itt,
    "ghost_ads": estimators.ghost_ads,
    "predicted_ghost_ads": estimators.predicted_ghost_ads,
    "naive": estimators.naive,
}
# Prediction misses high-intent users more often, so lift among P=1 differs from lift among all exposed users.
SCENARIOS = {
    "2% purchase rate": Config(n=50_000, under_prediction=(0.05, 0.5)),
    "0.1% purchase rate": Config(n=1_000_000, baseline_rate=0.001, under_prediction=(0.05, 0.5)),
    "spend": Config(n=50_000, mean_spend=40.0, under_prediction=(0.05, 0.5)),
}
NOT_A_GATE = {"0.1% purchase rate, 200,000 users": replace(SCENARIOS["0.1% purchase rate"], n=200_000)}
TARGETS = {"itt": "itt", "ghost_ads": "att", "predicted_ghost_ads": "late", "naive": "att"}
GATES = {
    1: "Predicted ghost ads LATE matches IV2SLS",
    2: "95% intervals cover the true lift about 95% of the time",
    3: "With zero true lift, about 5% of results are significant",
    4: "The naive estimator shows visible bias",
}


class Check(NamedTuple):
    gate: int
    name: str
    passed: bool
    detail: str
    counts: bool = True  # False: reported, but not part of the gate


def iv_checks(estimator: Estimator, seeds: Iterable[int] = range(5)) -> list[Check]:
    checks = []
    for name, config in SCENARIOS.items():
        gap = {"absolute": 0.0, "relative": 0.0}
        for seed in seeds:
            users = simulate(config, seed)
            result, expected = estimator(aggregate(users)), reference(users, "predicted_ghost_ads")
            for kind in gap:
                ours = getattr(result, kind)[:2]
                gaps = np.abs(np.divide(ours, getattr(expected, kind)) - 1)
                gap[kind] = float(np.max([gap[kind], *gaps]))  # np.max keeps NaN, which then fails
        for kind, worst in gap.items():
            detail = f"largest gap in estimate or standard error {worst:.1e}, allowed {IV_TOLERANCE:.0e}"
            checks.append(Check(1, f"{kind} lift, {name}", worst <= IV_TOLERANCE, detail))
    return checks


def draw_rows(config: Config, seed: int) -> list[Row]:
    """Totals for one test. Users are independent, so a large test is built from small pieces, which is faster."""
    pieces = max(1, config.n // PIECE)
    part = replace(config, n=config.n // pieces)
    return [row for i in range(pieces) for row in aggregate(simulate(part, seed * 1_000 + i))]


def run_batch(config: Config, tested: Estimators, seeds: range) -> Floats:
    """Results indexed by [seed, estimator, absolute or relative, value/se/low/high]."""
    return np.array([[fn(rows)[:2] for fn in tested.values()] for rows in (draw_rows(config, s) for s in seeds)])


def run(config: Config, tested: Estimators, runs: int, first_seed: int, mapper: Mapper) -> Floats:
    batches = [range(s, min(s + 50, first_seed + runs)) for s in range(first_seed, first_seed + runs, 50)]
    return np.concatenate(list(mapper(partial(run_batch, config, tested), batches)))


def covers(results: Floats, true: float) -> Bools:
    return np.asarray((results[:, 2] <= true) & (true <= results[:, 3]))


def rate_check(gate: int, name: str, hits: Bools, target: float) -> Check:
    rate, band = float(hits.mean()), BAND_IN_SE * math.sqrt(target * (1 - target) / hits.size)
    detail = f"{rate:.1%}, allowed {target - band:.1%} to {target + band:.1%}"
    return Check(gate, name, abs(rate - target) <= band, detail)


def simulation_checks(
    name: str, config: Config, tested: Estimators, runs: int = RUNS, mapper: Mapper = map
) -> list[Check]:
    checks = []
    true = truth(config)
    lifted = run(config, tested, runs, 1_000_000, mapper)
    null = run(replace(config, relative_lift=0.0), tested, runs, 2_000_000, mapper)
    for i, estimator in enumerate(tested):
        target: Lift = getattr(true, TARGETS[estimator])
        if estimator == "naive":
            ratio = float(lifted[:, i, 0, 0].mean() / target.absolute)
            detail = f"{ratio:.1f} times the true lift, needs at least {NAIVE_MIN_RATIO}"
            checks.append(Check(4, name, ratio >= NAIVE_MIN_RATIO, detail))
            continue
        for k, kind in enumerate(Lift._fields):
            label = f"{estimator}, {kind} lift, {name}"
            checks.append(rate_check(2, label, covers(lifted[:, i, k], target[k]), 0.95))
            checks.append(rate_check(3, label, ~covers(null[:, i, k], 0.0), 0.05))
    return checks


def is_written(estimator: Estimator) -> bool:
    try:
        estimator(aggregate(simulate(Config(n=10_000), 0)))
    except NotImplementedError:
        return False
    return True


def validate(tested: Estimators = ESTIMATORS, runs: int = RUNS, mapper: Mapper = map) -> list[Check]:
    written = {name: fn for name, fn in tested.items() if is_written(fn)}
    checks = []
    for name in [name for name in tested if name not in written]:
        gates = {"naive": [4], "predicted_ghost_ads": [1, 2, 3]}.get(name, [2, 3])
        checks += [Check(gate, name, False, "not written yet") for gate in gates]
    if "predicted_ghost_ads" in written:
        checks += iv_checks(written["predicted_ghost_ads"])
    if written:
        for name, config in SCENARIOS.items():
            checks += simulation_checks(name, config, written, runs, mapper)
    gated = {name: fn for name, fn in written.items() if name != "naive"}
    if gated:
        for name, config in NOT_A_GATE.items():
            checks += [check._replace(counts=False) for check in simulation_checks(name, config, gated, runs, mapper)]
    return sorted(checks, key=lambda check: check.gate)


def report(checks: list[Check]) -> bool:
    """Print every check and return whether all four gates passed."""
    passed = 0
    for gate, title in GATES.items():
        mine = [check for check in checks if check.gate == gate]
        counted = [check.passed for check in mine if check.counts]
        ok = bool(counted) and all(counted)
        passed += ok
        print(f"\n{'PASS' if ok else 'FAIL'}  Gate {gate}: {title}")
        for check in mine:
            status = "pass" if check.passed else "FAIL" if check.counts else "miss"
            print(f"      {status}  {check.name}: {check.detail}{'' if check.counts else ' (not a gate)'}")
    print(f"\n{passed} of {len(GATES)} gates passed. {'Ready' if passed == len(GATES) else 'Not ready'} for release.")
    return passed == len(GATES)


if __name__ == "__main__":
    with ProcessPoolExecutor(min(os.cpu_count() or 1, 20)) as pool:
        checks = validate(mapper=pool.map)
    sys.exit(0 if report(checks) else 1)
