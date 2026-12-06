from datetime import date

from yubi_pricer.daycount import DayCount
from yubi_pricer.schedule import build_schedule, cashflows
from yubi_pricer.termsheet import TermSheet


def make_cf(issue, maturity, coupon, freq=2, dc=DayCount.THIRTY_360_US, settle=None, **kw):
    ts = TermSheet("TEST", issue, maturity, coupon, freq, dc, **kw)
    periods = build_schedule(ts)
    return ts, periods, cashflows(ts, periods, settle or issue)


D = date
