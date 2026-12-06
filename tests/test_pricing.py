import math
import random

import pytest

from tests.helpers import D, make_cf
from yubi_pricer import reference
from yubi_pricer.daycount import DayCount
from yubi_pricer.errors import PricingError
from yubi_pricer.pricing import (clean_price, dirty_price, effective_annual,
                                 nominal_from_effective, risk_measures,
                                 yield_from_clean)
from yubi_pricer.sample_data import generate_bonds
from yubi_pricer.schedule import build_schedule, cashflows
from yubi_pricer.termsheet import TermSheet


def test_matches_excel_price_documentation_example():
    # PRICE(2008-02-15, 2017-11-15, 5.75%, 6.5%, 100, 2, 0) = 94.63436162
    _, _, cf = make_cf(D(2007, 11, 15), D(2017, 11, 15), 0.0575, settle=D(2008, 2, 15))
    assert clean_price(cf, 0.065) == pytest.approx(94.63436162, abs=1e-8)


def test_matches_excel_yield_documentation_example():
    _, _, cf = make_cf(D(2006, 11, 15), D(2016, 11, 15), 0.0575, settle=D(2008, 2, 15))
    assert yield_from_clean(cf, 95.04287) == pytest.approx(0.065, abs=1e-7)


@pytest.mark.parametrize("dc", [DayCount.THIRTY_360_US, DayCount.THIRTY_E_360,
                                DayCount.ACT_ACT_ICMA])
@pytest.mark.parametrize("freq", [1, 2, 4, 12])
def test_par_bond_prices_at_100_when_yield_equals_coupon(dc, freq):
    _, _, cf = make_cf(D(2024, 1, 15), D(2034, 1, 15), 0.0825, freq=freq, dc=dc)
    assert clean_price(cf, 0.0825) == pytest.approx(100.0, abs=1e-9)
    assert cf.accrued == 0.0


def test_zero_coupon_closed_form():
    _, _, cf = make_cf(D(2024, 1, 15), D(2029, 1, 15), 0.0, freq=2)
    assert clean_price(cf, 0.09) == pytest.approx(100.0 / (1.045 ** 10), rel=1e-13)


def test_annuity_formula_agreement():
    _, _, cf = make_cf(D(2024, 1, 15), D(2036, 1, 15), 0.0925, freq=4)
    closed = reference.closed_form_par_bond(0.0925, 0.11, 4, 48)
    assert float(closed) == pytest.approx(clean_price(cf, 0.11), rel=1e-12)


def test_clean_is_dirty_minus_accrued_and_accrued_bounded():
    ts, _, cf = make_cf(D(2024, 1, 15), D(2030, 1, 15), 0.08, freq=2, settle=D(2026, 12, 7))
    assert dirty_price(cf, 0.07) - clean_price(cf, 0.07) == pytest.approx(cf.accrued)
    assert 0.0 <= cf.accrued <= cf.coupons[0]


def test_accrued_zero_on_coupon_date_and_full_just_before_next():
    _, _, on = make_cf(D(2024, 1, 15), D(2030, 1, 15), 0.08, settle=D(2026, 1, 15))
    assert on.accrued == 0.0
    _, _, before = make_cf(D(2024, 1, 15), D(2030, 1, 15), 0.08, settle=D(2026, 7, 14))
    assert before.accrued == pytest.approx(before.coupons[0], rel=0.01)


def test_negative_and_extreme_yields():
    _, _, cf = make_cf(D(2024, 1, 15), D(2034, 1, 15), 0.05)
    assert clean_price(cf, -0.02) > 100.0
    assert 0.0 < clean_price(cf, 3.0) < 20.0
    with pytest.raises(PricingError):
        dirty_price(cf, -2.5)


def test_price_decreases_with_yield_across_random_bonds():
    for raw in generate_bonds(150, seed=5, with_spreads=False):
        ts = TermSheet.from_dict(raw)
        cf = cashflows(ts, build_schedule(ts), D(2026, 12, 7))
        prev = math.inf
        for y in (-0.01, 0.0, 0.03, 0.06, 0.09, 0.15, 0.4):
            p = dirty_price(cf, y)
            assert p < prev
            prev = p


def test_yield_round_trip_random_bonds():
    rng = random.Random(1)
    for raw in generate_bonds(300, seed=9, with_spreads=False):
        ts = TermSheet.from_dict(raw)
        cf = cashflows(ts, build_schedule(ts), D(2026, 12, 7))
        y = rng.uniform(-0.01, 0.30)
        back = yield_from_clean(cf, clean_price(cf, y))
        assert back == pytest.approx(y, abs=1e-9)


def test_solver_rejects_impossible_prices():
    _, _, cf = make_cf(D(2024, 1, 15), D(2034, 1, 15), 0.05)
    with pytest.raises(PricingError):
        yield_from_clean(cf, -5.0)
    with pytest.raises(PricingError):
        yield_from_clean(cf, float("nan"))
    with pytest.raises(PricingError):
        yield_from_clean(cf, 1e9)


def test_analytic_risk_matches_finite_differences():
    _, _, cf = make_cf(D(2024, 1, 15), D(2034, 1, 15), 0.07, settle=D(2026, 12, 7))
    y, h = 0.08, 1e-5
    p0, up, dn = dirty_price(cf, y), dirty_price(cf, y + h), dirty_price(cf, y - h)
    r = risk_measures(cf, y)
    assert r.modified == pytest.approx(-(up - dn) / (2 * h) / p0, rel=1e-7)
    assert r.convexity == pytest.approx((up - 2 * p0 + dn) / h ** 2 / p0, rel=1e-5)
    assert r.dv01 == pytest.approx(r.modified * p0 * 1e-4)
    assert r.yield_elasticity == pytest.approx(-r.modified * y)


def test_effective_nominal_conversion_round_trip():
    for f in (1, 2, 4, 12):
        assert nominal_from_effective(effective_annual(0.0875, f), f) == pytest.approx(0.0875)
