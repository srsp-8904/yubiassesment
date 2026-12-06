"""Day-count conventions.

Every convention exposes two things:

  days(d1, d2)      the day count the convention uses between two dates
                    (actual days for ACT/*, 30/360-style days otherwise)
  year_frac(d1, d2) the accrual fraction of a year

The pricing code needs `days` to work out where a settlement date sits inside
a coupon period, and `year_frac` to compute coupons for ACT-based bonds.
"""
from __future__ import annotations

import calendar
from datetime import date
from enum import Enum


class DayCount(str, Enum):
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360_US = "30/360US"
    THIRTY_E_360 = "30E/360"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"

    @classmethod
    def parse(cls, text: str) -> "DayCount":
        key = text.strip().upper().replace(" ", "")
        aliases = {
            "ACT/365": cls.ACT_365F,
            "ACT/365F": cls.ACT_365F,
            "ACTUAL/365": cls.ACT_365F,
            "ACT/360": cls.ACT_360,
            "30/360": cls.THIRTY_360_US,
            "30/360US": cls.THIRTY_360_US,
            "30U/360": cls.THIRTY_360_US,
            "30E/360": cls.THIRTY_E_360,
            "30/360E": cls.THIRTY_E_360,
            "ACT/ACT": cls.ACT_ACT_ICMA,
            "ACT/ACT-ICMA": cls.ACT_ACT_ICMA,
            "ACT/ACT-ISMA": cls.ACT_ACT_ICMA,
            "ACT/ACT-ISDA": cls.ACT_ACT_ISDA,
        }
        if key not in aliases:
            raise ValueError(f"unknown day count convention: {text!r}")
        return aliases[key]

    @property
    def is_bond_basis(self) -> bool:
        """True when a regular coupon is exactly rate/frequency."""
        return self in (DayCount.THIRTY_360_US, DayCount.THIRTY_E_360, DayCount.ACT_ACT_ICMA)


def _last_day_of_month(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def _is_feb_end(d: date) -> bool:
    return d.month == 2 and _last_day_of_month(d)


def _thirty_360_days(y1, m1, d1, y2, m2, d2) -> int:
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)


def days_30_360_us(a: date, b: date) -> int:
    """NASD / Excel basis 0 including the end-of-February rules."""
    d1, d2 = a.day, b.day
    if _is_feb_end(a) and _is_feb_end(b):
        d2 = 30
    if _is_feb_end(a):
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30
    return _thirty_360_days(a.year, a.month, d1, b.year, b.month, d2)


def days_30e_360(a: date, b: date) -> int:
    d1 = min(a.day, 30)
    d2 = min(b.day, 30)
    return _thirty_360_days(a.year, a.month, d1, b.year, b.month, d2)


def actual_days(a: date, b: date) -> int:
    return (b - a).days


def days_between(a: date, b: date, dc: DayCount) -> int:
    if dc is DayCount.THIRTY_360_US:
        return days_30_360_us(a, b)
    if dc is DayCount.THIRTY_E_360:
        return days_30e_360(a, b)
    return actual_days(a, b)


def _isda_year_frac(a: date, b: date) -> float:
    if a == b:
        return 0.0
    if a > b:
        return -_isda_year_frac(b, a)
    total = 0.0
    for year in range(a.year, b.year + 1):
        start = max(a, date(year, 1, 1))
        end = min(b, date(year + 1, 1, 1))
        span = (end - start).days
        if span > 0:
            total += span / (366 if calendar.isleap(year) else 365)
    return total


def year_frac(a: date, b: date, dc: DayCount, ref_days: int | None = None,
              freq: int | None = None) -> float:
    """Year fraction between a and b.

    ACT/ACT-ICMA is only well defined relative to a reference period, so the
    caller passes the reference period length (in days) and the frequency.
    """
    if dc is DayCount.ACT_365F:
        return (b - a).days / 365.0
    if dc is DayCount.ACT_360:
        return (b - a).days / 360.0
    if dc is DayCount.THIRTY_360_US:
        return days_30_360_us(a, b) / 360.0
    if dc is DayCount.THIRTY_E_360:
        return days_30e_360(a, b) / 360.0
    if dc is DayCount.ACT_ACT_ISDA:
        return _isda_year_frac(a, b)
    if dc is DayCount.ACT_ACT_ICMA:
        if not ref_days or not freq:
            raise ValueError("ACT/ACT-ICMA needs ref_days and freq")
        return (b - a).days / (ref_days * freq)
    raise ValueError(dc)
