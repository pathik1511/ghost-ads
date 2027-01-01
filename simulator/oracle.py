"""Reference answers from linearmodels, computed on user-level data instead of totals."""

from typing import NamedTuple

import numpy as np
from linearmodels.iv import IV2SLS

from simulator.simulate import Bools, Floats, Users


class Reference(NamedTuple):
    absolute: tuple[float, float]  # (estimate, robust standard error)
    relative: tuple[float, float]


def iv(y: Floats, x: Floats, z: Bools) -> tuple[float, float]:
    """Regress y on x with instrument z. Robust standard errors, dividing by n."""
    fit = IV2SLS(y, np.ones((y.size, 1)), x[:, None], z.astype(float)[:, None]).fit(cov_type="robust")
    return float(fit.params.iloc[1]), float(fit.std_errors.iloc[1])


def reference(users: Users, name: str) -> Reference:
    y, d, untouched, z = comparison(users, name)
    # Relative lift is also an IV estimate: replace exposure with minus the outcome of users the ad did not reach.
    return Reference(iv(y, d, z), iv(y, -untouched, z))


def relative_lift_t(users: Users, name: str, lift: float) -> float:
    """t-statistic for the claim that relative lift equals `lift`. A Fieller interval keeps every claim with |t| <= z."""
    y, _, untouched, z = comparison(users, name)
    gap, se = iv(y + lift * untouched, z.astype(float), z)
    return gap / se


def comparison(users: Users, name: str) -> tuple[Floats, Floats, Floats, Bools]:
    """Outcome, whether the ad reached the user, outcome if it did not (else 0), and group."""
    t, x = users.treated, users.exposed
    keep, group, effect_on = {
        "itt": (np.ones_like(t), t, t),
        "ghost_ads": (x | users.ghost, t, t),
        "predicted_ghost_ads": (users.predicted, t, x),
        "naive": (t, x, x),
    }[name]
    y, d = users.y[keep], effect_on[keep]
    return y, d.astype(float), y * ~d, group[keep]
