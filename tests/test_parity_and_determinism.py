import random
from decimal import Decimal

import numpy as np
import pytest

from tests.helpers import D
from yubi_pricer import reference
from yubi_pricer.batch import ERR_BAD_INPUT, OK, BondBatch, ScheduleCache
from yubi_pricer.pricing import clean_price, dirty_price, risk_measures, yield_from_clean
from yubi_pricer.sample_data import DEFAULT_SETTLE, generate_bonds
from yubi_pricer.termsheet import TermSheet


@pytest.fixture(scope="module")
def universe():
    raws = generate_bonds(400, seed=17, with_spreads=False)
    sheets = [TermSheet.from_dict(r) for r in raws]
    cache = ScheduleCache()
    cfs = [cache.cashflows(ts, DEFAULT_SETTLE) for ts in sheets]
    rng = random.Random(3)
    ys = np.array([rng.uniform(0.02, 0.20) for _ in cfs])
    return cfs, ys


def test_scalar_matches_decimal_reference(universe):
    cfs, ys = universe
    for cf, y in zip(cfs, ys):
        ref = reference.dirty_price(cf, float(y))
        got = dirty_price(cf, float(y))
        assert abs(Decimal(got) - ref) / ref < Decimal("1e-13")


def test_batch_matches_decimal_reference(universe):
    cfs, ys = universe
    batch = BondBatch.from_cashflows(cfs)
    got = batch.dirty(ys)
    for k, cf in enumerate(cfs):
        ref = reference.dirty_price(cf, float(ys[k]))
        assert abs(Decimal(float(got[k])) - ref) / ref < Decimal("1e-12")


def test_batch_matches_scalar_for_price_risk_and_yield(universe):
    cfs, ys = universe
    batch = BondBatch.from_cashflows(cfs)
    clean = batch.clean(ys)
    risk = batch.risk(ys)
    solved, status = batch.solve_yields(clean)
    assert (status == OK).all()
    for k, cf in enumerate(cfs):
        assert clean[k] == pytest.approx(clean_price(cf, float(ys[k])), rel=1e-12)
        r = risk_measures(cf, float(ys[k]))
        assert risk["modified"][k] == pytest.approx(r.modified, rel=1e-11)
        assert risk["convexity"][k] == pytest.approx(r.convexity, rel=1e-11)
        assert solved[k] == pytest.approx(yield_from_clean(cf, float(clean[k])), abs=1e-9)
        assert solved[k] == pytest.approx(ys[k], abs=1e-9)


def test_repeated_runs_are_bit_identical(universe):
    cfs, ys = universe
    a = BondBatch.from_cashflows(cfs)
    b = BondBatch.from_cashflows(cfs)
    assert np.array_equal(a.dirty(ys), a.dirty(ys))
    assert np.array_equal(a.dirty(ys), b.dirty(ys))
    sa, _ = a.solve_yields(a.clean(ys))
    sb, _ = b.solve_yields(b.clean(ys))
    assert np.array_equal(sa, sb)


def test_result_does_not_depend_on_batch_order(universe):
    cfs, ys = universe
    perm = np.random.default_rng(0).permutation(len(cfs))
    straight = BondBatch.from_cashflows(cfs).dirty(ys)
    shuffled = BondBatch.from_cashflows([cfs[i] for i in perm]).dirty(ys[perm])
    assert np.allclose(shuffled, straight[perm], rtol=1e-13, atol=0.0)


def test_one_bad_row_does_not_poison_the_batch(universe):
    cfs, _ = universe
    batch = BondBatch.from_cashflows(cfs[:5])
    clean = np.array([100.0, -3.0, 95.0, np.nan, 101.0])
    y, status = batch.solve_yields(clean)
    assert status[1] == ERR_BAD_INPUT and status[3] == ERR_BAD_INPUT
    assert np.isnan(y[1]) and np.isnan(y[3])
    ok = [0, 2, 4]
    assert (status[ok] == OK).all()
    alone, _ = BondBatch.from_cashflows([cfs[0], cfs[2], cfs[4]]).solve_yields(clean[ok])
    assert np.array_equal(y[ok], alone)


def test_batch_rejects_domain_error(universe):
    cfs, ys = universe
    batch = BondBatch.from_cashflows(cfs[:3])
    with pytest.raises(Exception):
        batch.dirty(np.array([0.05, -9.0, 0.05]))
