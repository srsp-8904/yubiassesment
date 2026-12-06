"""Price elasticity of demand from book-building style order data.

Model: q(p) = A * p^(-e), fitted by OLS on log q = log A - e * log p.
e > 1 means demand is elastic (a price rise cuts total order value).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .errors import PricingError

# two-sided 95% Student-t critical values for df = 1..30; 1.96 beyond that
_T95 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
        2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
        2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)


@dataclass(frozen=True)
class DemandFit:
    elasticity: float
    scale: float            # A in q = A * p^-e
    std_error: float
    ci_low: float
    ci_high: float
    r_squared: float
    n: int

    def quantity_at(self, price: float) -> float:
        return self.scale * price ** (-self.elasticity)

    def clearing_price(self, issue_size: float) -> float:
        """Highest price at which fitted demand still covers the issue size."""
        if issue_size <= 0:
            raise PricingError("issue size must be positive")
        if self.elasticity <= 0:
            raise PricingError("fitted demand is not downward sloping")
        return (self.scale / issue_size) ** (1.0 / self.elasticity)


def fit_demand(prices: Sequence[float], quantities: Sequence[float]) -> DemandFit:
    n = len(prices)
    if n != len(quantities):
        raise PricingError("prices and quantities differ in length")
    if n < 3:
        raise PricingError("need at least 3 observations to fit a demand curve")
    if min(prices) <= 0 or min(quantities) <= 0:
        raise PricingError("prices and quantities must be positive")

    x = [math.log(p) for p in prices]
    y = [math.log(q) for q in quantities]
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    if sxx == 0.0:
        raise PricingError("all prices identical; elasticity is not identified")
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    slope = sxy / sxx
    intercept = my - slope * mx
    resid = [b - (intercept + slope * a) for a, b in zip(x, y)]
    sse = sum(r * r for r in resid)
    sst = sum((b - my) ** 2 for b in y)
    dof = n - 2
    se = math.sqrt(sse / dof / sxx)
    t = _T95[dof - 1] if dof <= 30 else 1.96
    e = -slope
    return DemandFit(
        elasticity=e, scale=math.exp(intercept), std_error=se,
        ci_low=e - t * se, ci_high=e + t * se,
        r_squared=1.0 - sse / sst if sst > 0 else 1.0, n=n,
    )


def arc_elasticity(p1: float, q1: float, p2: float, q2: float) -> float:
    """Midpoint (arc) elasticity between two observed points."""
    if min(p1, q1, p2, q2) <= 0 or p1 == p2:
        raise PricingError("arc elasticity needs two distinct positive price points")
    return -((q2 - q1) / ((q1 + q2) / 2.0)) / ((p2 - p1) / ((p1 + p2) / 2.0))
