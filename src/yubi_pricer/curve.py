"""Zero curve built from market data, and curve-based bond pricing."""
from __future__ import annotations

import bisect
import csv
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .errors import PricingError
from .schedule import CashflowSet


@dataclass(frozen=True)
class ZeroCurve:
    """Continuously compounded zero rates, linear in tenor, flat outside the range."""
    tenors: tuple[float, ...]     # years, strictly increasing
    rates: tuple[float, ...]

    def __post_init__(self):
        if len(self.tenors) != len(self.rates) or not self.tenors:
            raise PricingError("curve needs matching, non-empty tenor and rate lists")
        if any(b <= a for a, b in zip(self.tenors, self.tenors[1:])):
            raise PricingError("curve tenors must be strictly increasing")
        if self.tenors[0] < 0:
            raise PricingError("curve tenors must be non-negative")
        if not all(math.isfinite(r) for r in self.rates):
            raise PricingError("curve contains a non-finite rate")

    def zero(self, t: float) -> float:
        ts, rs = self.tenors, self.rates
        if t <= ts[0]:
            return rs[0]
        if t >= ts[-1]:
            return rs[-1]
        i = bisect.bisect_right(ts, t)
        w = (t - ts[i - 1]) / (ts[i] - ts[i - 1])
        return rs[i - 1] + w * (rs[i] - rs[i - 1])

    def discount(self, t: float) -> float:
        return math.exp(-self.zero(t) * t)

    @classmethod
    def from_csv(cls, path: str | Path) -> "ZeroCurve":
        tenors, rates = [], []
        with open(path, newline="") as fh:
            for row in csv.DictReader(fh):
                tenors.append(float(row["tenor_years"]))
                rates.append(float(row["zero_rate"]))
        order = sorted(range(len(tenors)), key=tenors.__getitem__)
        return cls(tuple(tenors[i] for i in order), tuple(rates[i] for i in order))


def curve_dirty_price(cf: CashflowSet, curve: ZeroCurve, spread: float = 0.0) -> float:
    """PV of the flows on the curve plus a continuously compounded credit spread.

    Uses the business-day-adjusted payment dates, which is where holiday rolls
    actually change the price.
    """
    total = 0.0
    for amt, d in zip(cf.amounts, cf.pay_dates):
        t = max((d - cf.settle).days, 0) / 365.0
        total += amt * curve.discount(t) * math.exp(-spread * t)
    return total
