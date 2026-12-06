import pytest

from tests.helpers import D
from yubi_pricer.daycount import DayCount, days_30_360_us, days_30e_360, year_frac


def test_30_360_us_month_end_rules():
    assert days_30_360_us(D(2024, 1, 31), D(2024, 2, 29)) == 29
    assert days_30_360_us(D(2023, 2, 28), D(2023, 3, 31)) == 30
    assert days_30_360_us(D(2024, 1, 30), D(2024, 3, 31)) == 60
    assert days_30_360_us(D(2024, 2, 29), D(2025, 2, 28)) == 360


def test_30e_360():
    assert days_30e_360(D(2020, 1, 31), D(2020, 3, 31)) == 60
    assert days_30e_360(D(2020, 1, 30), D(2020, 3, 30)) == 60


def test_act_act_isda_known_value():
    # worked example from the ISDA definitions: 61/365 + 121/366
    got = year_frac(D(2003, 11, 1), D(2004, 5, 1), DayCount.ACT_ACT_ISDA)
    assert got == pytest.approx(0.497724, abs=1e-6)


def test_act_act_isda_is_additive():
    a, b, c = D(2023, 3, 1), D(2024, 2, 10), D(2025, 6, 30)
    whole = year_frac(a, c, DayCount.ACT_ACT_ISDA)
    parts = year_frac(a, b, DayCount.ACT_ACT_ISDA) + year_frac(b, c, DayCount.ACT_ACT_ISDA)
    assert whole == pytest.approx(parts, abs=1e-12)


def test_act_365_and_360():
    assert year_frac(D(2024, 1, 1), D(2025, 1, 1), DayCount.ACT_365F) == pytest.approx(366 / 365)
    assert year_frac(D(2024, 1, 1), D(2024, 7, 1), DayCount.ACT_360) == pytest.approx(182 / 360)


def test_icma_needs_reference_period():
    with pytest.raises(ValueError):
        year_frac(D(2024, 1, 1), D(2024, 7, 1), DayCount.ACT_ACT_ICMA)
    got = year_frac(D(2024, 1, 1), D(2024, 7, 1), DayCount.ACT_ACT_ICMA, ref_days=182, freq=2)
    assert got == pytest.approx(0.5)


def test_parse_aliases_and_rejects_garbage():
    assert DayCount.parse("act/365") is DayCount.ACT_365F
    assert DayCount.parse("30/360") is DayCount.THIRTY_360_US
    with pytest.raises(ValueError):
        DayCount.parse("ACT/999")
