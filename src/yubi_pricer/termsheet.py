"""Term sheet model and validation."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from .calendars import BusinessDayConvention
from .daycount import DayCount
from .errors import PricingError

VALID_FREQUENCIES = (1, 2, 4, 12)


def parse_date(value: Any) -> date:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        raise PricingError(f"bad date {value!r}, expected YYYY-MM-DD") from None


@dataclass(frozen=True)
class TermSheet:
    isin: str
    issue_date: date
    maturity: date
    coupon_rate: float                    # decimal, 0.0875 means 8.75%
    frequency: int = 2
    day_count: DayCount = DayCount.THIRTY_360_US
    bdc: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    eom: bool = False
    # (date, fraction of original face repaid on that date); the remainder
    # is paid at maturity. Empty for a bullet bond.
    amortization: tuple[tuple[date, float], ...] = field(default_factory=tuple)

    def __post_init__(self):
        if self.frequency not in VALID_FREQUENCIES:
            raise PricingError(f"{self.isin}: frequency must be one of {VALID_FREQUENCIES}")
        if self.maturity <= self.issue_date:
            raise PricingError(f"{self.isin}: maturity must be after issue date")
        if not (0.0 <= self.coupon_rate < 1.0):
            raise PricingError(f"{self.isin}: coupon_rate must be a decimal in [0, 1)")
        total = 0.0
        seen = set()
        for d, frac in self.amortization:
            if not (0.0 < frac < 1.0):
                raise PricingError(f"{self.isin}: amortization fraction must be in (0, 1)")
            if d in seen:
                raise PricingError(f"{self.isin}: duplicate amortization date {d}")
            if not (self.issue_date < d < self.maturity):
                raise PricingError(f"{self.isin}: amortization date {d} outside (issue, maturity)")
            seen.add(d)
            total += frac
        if total >= 1.0 - 1e-12 and self.amortization:
            raise PricingError(f"{self.isin}: amortization fractions must sum to less than 1")

    @classmethod
    def from_dict(cls, raw: dict) -> "TermSheet":
        try:
            amort = tuple(
                (parse_date(a["date"]), float(a["fraction"]))
                for a in raw.get("amortization", [])
            )
            return cls(
                isin=str(raw["isin"]),
                issue_date=parse_date(raw["issue_date"]),
                maturity=parse_date(raw["maturity"]),
                coupon_rate=float(raw["coupon_rate"]),
                frequency=int(raw.get("frequency", 2)),
                day_count=DayCount.parse(raw.get("day_count", "30/360US")),
                bdc=BusinessDayConvention.parse(raw.get("bdc", "FOLLOWING")),
                eom=bool(raw.get("eom", False)),
                amortization=tuple(sorted(amort)),
            )
        except KeyError as exc:
            raise PricingError(f"term sheet missing field {exc.args[0]!r}") from None
        except (TypeError, ValueError) as exc:
            if isinstance(exc, PricingError):
                raise
            raise PricingError(f"bad term sheet: {exc}") from None
