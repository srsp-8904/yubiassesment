import pytest

from tests.helpers import D, make_cf
from yubi_pricer.calendars import BusinessDayConvention as B, Calendar, add_months
from yubi_pricer.daycount import DayCount
from yubi_pricer.errors import PricingError
from yubi_pricer.schedule import build_schedule, cashflows
from yubi_pricer.termsheet import TermSheet


def test_business_day_conventions():
    cal = Calendar([D(2026, 12, 25)])
    sat = D(2026, 12, 5)
    assert cal.adjust(sat, B.FOLLOWING) == D(2026, 12, 7)
    assert cal.adjust(sat, B.PRECEDING) == D(2026, 12, 4)
    assert cal.adjust(sat, B.UNADJUSTED) == sat
    assert cal.adjust(D(2026, 12, 25), B.FOLLOWING) == D(2026, 12, 28)


def test_modified_following_does_not_cross_month():
    cal = Calendar()
    sat_month_end = D(2026, 10, 31)
    assert cal.adjust(sat_month_end, B.FOLLOWING) == D(2026, 11, 2)
    assert cal.adjust(sat_month_end, B.MODIFIED_FOLLOWING) == D(2026, 10, 30)


def test_add_months_keeps_roll_day():
    assert add_months(D(2030, 8, 31), -6, roll_day=31) == D(2030, 2, 28)
    assert add_months(D(2030, 2, 28), 6, roll_day=31) == D(2030, 8, 31)
    assert add_months(D(2024, 2, 10), 0, eom=True) == D(2024, 2, 29)


def test_regular_schedule_dates():
    ts, periods, _ = make_cf(D(2024, 1, 15), D(2026, 1, 15), 0.08)
    assert [p.end for p in periods] == [D(2024, 7, 15), D(2025, 1, 15),
                                        D(2025, 7, 15), D(2026, 1, 15)]
    assert all(p.coupon_factor == 0.5 for p in periods)


def test_front_stub():
    ts, periods, _ = make_cf(D(2024, 3, 10), D(2026, 1, 15), 0.08)
    first = periods[0]
    assert first.start == D(2024, 3, 10)
    assert first.ref_start == D(2024, 1, 15)
    assert first.end == D(2024, 7, 15)
    assert first.coupon_factor == pytest.approx(125 / 360)
    assert len(periods) == 4


def test_month_end_maturity_roll():
    ts, periods, _ = make_cf(D(2025, 8, 31), D(2027, 8, 31), 0.07)
    ends = [p.end for p in periods]
    assert D(2026, 2, 28) in ends and D(2027, 2, 28) in ends
    assert D(2026, 8, 31) in ends


def test_principal_conserved_for_bullet_and_amortizing():
    _, _, cf = make_cf(D(2024, 1, 15), D(2027, 1, 15), 0.09, freq=4)
    assert sum(cf.principals) == pytest.approx(100.0)
    am = ((D(2025, 1, 15), 0.25), (D(2026, 1, 15), 0.25))
    ts = TermSheet("AM", D(2024, 1, 15), D(2027, 1, 15), 0.09, 4, amortization=am)
    cf2 = cashflows(ts, build_schedule(ts), D(2024, 1, 15))
    assert sum(cf2.principals) == pytest.approx(100.0)
    # coupons shrink as principal is repaid
    assert cf2.coupons[8] < cf2.coupons[0]


def test_amortization_off_schedule_is_rejected():
    am = ((D(2025, 2, 3), 0.25),)
    ts = TermSheet("AM", D(2024, 1, 15), D(2027, 1, 15), 0.09, 4, amortization=am)
    with pytest.raises(PricingError):
        build_schedule(ts)


def test_amortizing_pool_factor_normalisation():
    am = ((D(2025, 1, 15), 0.5),)
    ts = TermSheet("AM", D(2024, 1, 15), D(2026, 1, 15), 0.10, 1, amortization=am)
    cf = cashflows(ts, build_schedule(ts), D(2025, 3, 1))
    # half the face is left; per 100 outstanding the redemption is still 100
    assert cf.outstanding_factor == pytest.approx(0.5)
    assert sum(cf.principals) == pytest.approx(100.0)


def test_settlement_bounds():
    ts = TermSheet("X", D(2024, 1, 15), D(2026, 1, 15), 0.08)
    periods = build_schedule(ts)
    with pytest.raises(PricingError):
        cashflows(ts, periods, D(2026, 1, 15))
    with pytest.raises(PricingError):
        cashflows(ts, periods, D(2023, 12, 31))


def test_termsheet_validation():
    with pytest.raises(PricingError):
        TermSheet("X", D(2026, 1, 15), D(2024, 1, 15), 0.08)
    with pytest.raises(PricingError):
        TermSheet("X", D(2024, 1, 15), D(2026, 1, 15), 0.08, frequency=3)
    with pytest.raises(PricingError):
        TermSheet("X", D(2024, 1, 15), D(2026, 1, 15), 1.5)
    with pytest.raises(PricingError):
        TermSheet.from_dict({"isin": "X", "maturity": "2026-01-15"})
    with pytest.raises(PricingError):
        TermSheet.from_dict({"isin": "X", "issue_date": "15/01/2024",
                             "maturity": "2026-01-15", "coupon_rate": 0.08})
