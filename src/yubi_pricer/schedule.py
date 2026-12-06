"""Coupon schedule generation and cash-flow extraction."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .calendars import Calendar, add_months
from .daycount import DayCount, days_between, year_frac
from .errors import PricingError
from .termsheet import TermSheet


@dataclass(frozen=True)
class Period:
    start: date            # accrual start (issue date for a front stub)
    end: date              # unadjusted coupon date
    pay_date: date         # end rolled by the business day convention
    ref_start: date        # start of the notional regular period
    ref_days: float        # convention day count of the regular period
    coupon_factor: float   # coupon per unit of outstanding principal, in units of rate
    principal: float       # fraction of ORIGINAL face repaid at the end of the period
    outstanding: float     # fraction of original face outstanding during the period


def ref_period_days(dc: DayCount, freq: int, ref_start: date, end: date) -> float:
    """Length of a 'regular' period in the units used by dc.days()."""
    if dc in (DayCount.THIRTY_360_US, DayCount.THIRTY_E_360, DayCount.ACT_360):
        return 360.0 / freq
    if dc is DayCount.ACT_365F:
        return 365.0 / freq
    return float((end - ref_start).days)


def _coupon_factor(ts: TermSheet, start: date, end: date, ref_start: date,
                   ref_days: float, is_stub: bool) -> float:
    dc = ts.day_count
    if dc.is_bond_basis and not is_stub:
        return 1.0 / ts.frequency
    if dc is DayCount.ACT_ACT_ICMA:
        return year_frac(start, end, dc, ref_days=int(ref_days), freq=ts.frequency)
    return year_frac(start, end, dc)


def build_schedule(ts: TermSheet, cal: Calendar | None = None) -> list[Period]:
    cal = cal or Calendar()
    step = 12 // ts.frequency

    # walk backwards from maturity so the stub (if any) lands at the front
    dates = [ts.maturity]
    k = 1
    while dates[-1] > ts.issue_date:
        nxt = add_months(ts.maturity, -k * step, eom=ts.eom, roll_day=ts.maturity.day)
        dates.append(nxt)
        k += 1
        if k > 12 * 100:
            raise PricingError(f"{ts.isin}: schedule too long")
    dates.reverse()
    anchor = dates[0]          # on or before issue date
    boundaries = dates[1:]

    amort = dict(ts.amortization)
    unknown = set(amort) - set(boundaries)
    if unknown:
        raise PricingError(
            f"{ts.isin}: amortization dates must fall on coupon dates, got {sorted(unknown)}"
        )

    periods = []
    outstanding = 1.0
    prev = anchor
    for i, end in enumerate(boundaries):
        is_stub = i == 0 and anchor < ts.issue_date
        start = ts.issue_date if is_stub else prev
        ref_start = prev
        ref_days = ref_period_days(ts.day_count, ts.frequency, ref_start, end)
        factor = _coupon_factor(ts, start, end, ref_start, ref_days, is_stub)
        if end == ts.maturity:
            repaid = outstanding
        else:
            repaid = amort.get(end, 0.0)
        periods.append(Period(
            start=start, end=end,
            pay_date=cal.adjust(end, ts.bdc),
            ref_start=ref_start, ref_days=ref_days,
            coupon_factor=factor, principal=repaid, outstanding=outstanding,
        ))
        outstanding -= repaid
        prev = end
    return periods


@dataclass(frozen=True)
class CashflowSet:
    """Everything the pricer needs for one bond at one settlement date.

    Amounts are per 100 of the principal outstanding at settlement.
    exponents[j] is the discount exponent (in coupon periods) of flow j.
    """
    isin: str
    frequency: int
    pay_dates: tuple[date, ...]
    coupons: tuple[float, ...]
    principals: tuple[float, ...]
    exponents: tuple[float, ...]
    accrued: float
    outstanding_factor: float
    settle: date

    @property
    def amounts(self) -> tuple[float, ...]:
        return tuple(c + p for c, p in zip(self.coupons, self.principals))


def cashflows(ts: TermSheet, periods: list[Period], settle: date) -> CashflowSet:
    if settle >= ts.maturity:
        raise PricingError(f"{ts.isin}: settlement {settle} is on or after maturity")
    if settle < ts.issue_date:
        raise PricingError(f"{ts.isin}: settlement {settle} is before issue date")

    cur = next(i for i, p in enumerate(periods) if p.end > settle)
    p0 = periods[cur]
    dc = ts.day_count
    outstanding_now = p0.outstanding

    w = days_between(settle, p0.end, dc) / p0.ref_days
    if dc is DayCount.ACT_ACT_ISDA:
        acc_factor = year_frac(p0.start, settle, dc)
    else:
        acc_factor = days_between(p0.start, settle, dc) / (p0.ref_days * ts.frequency)
    accrued = 100.0 * ts.coupon_rate * acc_factor * (p0.outstanding / outstanding_now)

    pay_dates, coupons, principals, exps = [], [], [], []
    for j, p in enumerate(periods[cur:]):
        scale = 100.0 / outstanding_now
        pay_dates.append(p.pay_date)
        coupons.append(scale * p.outstanding * ts.coupon_rate * p.coupon_factor)
        principals.append(scale * p.principal)
        exps.append(w + j)

    return CashflowSet(
        isin=ts.isin, frequency=ts.frequency,
        pay_dates=tuple(pay_dates), coupons=tuple(coupons),
        principals=tuple(principals), exponents=tuple(exps),
        accrued=accrued, outstanding_factor=outstanding_now, settle=settle,
    )
