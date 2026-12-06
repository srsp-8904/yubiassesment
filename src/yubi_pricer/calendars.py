"""Business-day calendar and date rolling."""
from __future__ import annotations

import calendar
from datetime import date, timedelta
from enum import Enum
from typing import Iterable


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"

    @classmethod
    def parse(cls, text: str) -> "BusinessDayConvention":
        key = text.strip().upper().replace(" ", "_")
        try:
            return cls(key)
        except ValueError:
            raise ValueError(f"unknown business day convention: {text!r}") from None


class Calendar:
    """Weekends plus an explicit holiday set. Holidays are data, not code."""

    def __init__(self, holidays: Iterable[date] = ()):
        self.holidays = frozenset(holidays)

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def adjust(self, d: date, bdc: BusinessDayConvention) -> date:
        if bdc is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        if bdc is BusinessDayConvention.FOLLOWING:
            return self._roll(d, 1)
        if bdc is BusinessDayConvention.PRECEDING:
            return self._roll(d, -1)
        # modified following: go forward unless that crosses a month end
        fwd = self._roll(d, 1)
        if fwd.month != d.month:
            return self._roll(d, -1)
        return fwd

    def _roll(self, d: date, step: int) -> date:
        cur = d
        # a calendar with a year of consecutive holidays is a data error
        for _ in range(400):
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                return cur
        raise ValueError("no business day found within 400 days; check holiday list")


def add_months(d: date, months: int, eom: bool = False, roll_day: int | None = None) -> date:
    """Add months, clamping the day to the month length.

    roll_day lets a backward-generated schedule keep the original day of month
    (31st -> 30th -> 31st) instead of drifting after a short month.
    """
    total = d.year * 12 + (d.month - 1) + months
    year, month = divmod(total, 12)
    month += 1
    last = calendar.monthrange(year, month)[1]
    if eom:
        return date(year, month, last)
    day = roll_day if roll_day is not None else d.day
    return date(year, month, min(day, last))
