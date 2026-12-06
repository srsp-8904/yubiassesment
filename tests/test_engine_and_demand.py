import math
from datetime import timedelta

import pytest

from tests.helpers import D
from yubi_pricer.calendars import Calendar
from yubi_pricer.curve import ZeroCurve
from yubi_pricer.demand import arc_elasticity, fit_demand
from yubi_pricer.engine import BondPricingEngine
from yubi_pricer.errors import PricingError
from yubi_pricer.sample_data import DEFAULT_SETTLE, generate_bonds, sample_curve_rows

SETTLE = D(2026, 12, 7)


def bond(isin="INE000000001", **over):
    base = dict(isin=isin, issue_date="2024-01-15", maturity="2031-01-15",
                coupon_rate=0.09, frequency=2, day_count="30/360US", **{"yield": 0.10})
    base.update(over)
    return {k: v for k, v in base.items() if v is not None}


def test_bad_rows_are_isolated_and_good_rows_unchanged():
    eng = BondPricingEngine()
    clean_alone = eng.price([bond()], SETTLE)[0]
    mixed = eng.price([
        bond("A"),
        bond("B", maturity="2020-01-01"),            # matures before issue
        bond("C", coupon_rate=None),                 # missing field
        bond("D", clean_price=99.0),                 # two quotes
        bond("E", **{"yield": -5.0}),                # outside discount domain
        bond("F", maturity="2026-12-07"),            # matures on settlement
        bond("G", clean_price=-4.0, **{"yield": None}),
        bond("H"),
    ], SETTLE)
    status = [r.ok for r in mixed]
    assert status == [True, False, False, False, False, False, False, True]
    assert mixed[0].clean == clean_alone.clean == mixed[7].clean


def test_yield_and_price_quotes_are_consistent():
    eng = BondPricingEngine()
    by_yield = eng.price([bond()], SETTLE)[0]
    by_price = eng.price([bond(clean_price=by_yield.clean, **{"yield": None})], SETTLE)[0]
    assert by_price.yield_nominal == pytest.approx(0.10, abs=1e-9)
    assert by_price.dv01 == pytest.approx(by_yield.dv01, rel=1e-8)


def test_spread_quote_without_curve_is_a_row_error():
    r = BondPricingEngine().price([bond(spread=0.02, **{"yield": None})], SETTLE)[0]
    assert not r.ok and "zero curve" in r.status


def test_spread_quote_matches_flat_curve_closed_form():
    z, spread = 0.07, 0.02
    curve = ZeroCurve((1.0, 10.0), (z, z))
    eng = BondPricingEngine(Calendar(), curve)
    zero = dict(isin="Z", issue_date="2026-06-01", maturity="2030-06-03", coupon_rate=0.0,
                frequency=1, day_count="ACT/365F", spread=spread)
    r = eng.price([zero], SETTLE)[0]
    t = (D(2030, 6, 3) - SETTLE).days / 365.0
    assert r.ok
    assert r.dirty == pytest.approx(100.0 * math.exp(-(z + spread) * t), rel=1e-12)


def test_holiday_changes_curve_price_but_not_yield_price():
    curve = ZeroCurve((1.0,), (0.07,))
    plain = BondPricingEngine(Calendar(), curve)
    holiday = BondPricingEngine(Calendar([D(2030, 6, 3)]), curve)
    zero = dict(isin="Z", issue_date="2026-06-01", maturity="2030-06-03", coupon_rate=0.0,
                frequency=1, day_count="ACT/365F", spread=0.01)
    assert holiday.price([zero], SETTLE)[0].dirty < plain.price([zero], SETTLE)[0].dirty
    q = dict(zero, **{"yield": 0.08})
    q.pop("spread")
    assert holiday.price([q], SETTLE)[0].dirty == plain.price([q], SETTLE)[0].dirty


def test_whole_sample_universe_prices_without_errors():
    rows = sample_curve_rows()
    curve = ZeroCurve(tuple(t for t, _ in rows), tuple(r for _, r in rows))
    eng = BondPricingEngine(Calendar(), curve)
    results = eng.price(generate_bonds(500, seed=2), DEFAULT_SETTLE)
    assert all(r.ok for r in results)
    assert all(r.accrued >= 0 and r.dirty > 0 for r in results)


def test_schedule_cache_is_reused_across_settlement_dates():
    eng = BondPricingEngine()
    raws = [bond("A"), bond("B")]
    eng.price(raws, SETTLE)
    eng.price(raws, SETTLE + timedelta(days=30))
    assert len(eng.cache) == 2


def test_demand_fit_recovers_exact_elasticity_without_noise():
    prices = [95.0, 98.0, 100.0, 103.0, 106.0]
    qty = [1000.0 * (p / 100.0) ** -2.0 for p in prices]
    fit = fit_demand(prices, qty)
    assert fit.elasticity == pytest.approx(2.0, abs=1e-9)
    assert fit.r_squared == pytest.approx(1.0)
    assert fit.quantity_at(100.0) == pytest.approx(1000.0 * 1.0, rel=1e-9)
    assert fit.clearing_price(1000.0) == pytest.approx(100.0, rel=1e-9)


def test_arc_elasticity_known_value():
    assert arc_elasticity(100, 1000, 110, 800) == pytest.approx(7 / 3, rel=1e-12)


def test_demand_fit_rejects_degenerate_input():
    with pytest.raises(PricingError):
        fit_demand([100, 100, 100], [1, 2, 3])
    with pytest.raises(PricingError):
        fit_demand([100, 101], [1, 2])
    with pytest.raises(PricingError):
        fit_demand([100, 101, -1], [1, 2, 3])
