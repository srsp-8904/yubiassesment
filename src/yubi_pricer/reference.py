"""Arbitrary-precision reference used to check the float64 engines.

Same cash flows, but every operation runs in Decimal with 60 digits, so the
only thing being tested is floating-point behaviour of the fast paths.
"""
from __future__ import annotations

from decimal import Decimal, localcontext

from .schedule import CashflowSet

PRECISION = 60


def dirty_price(cf: CashflowSet, y: float) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PRECISION
        growth = Decimal(1) + Decimal(y) / Decimal(cf.frequency)
        total = Decimal(0)
        for amt, e in zip(cf.amounts, cf.exponents):
            total += Decimal(amt) * (growth ** (-Decimal(e)))
        return total


def clean_price(cf: CashflowSet, y: float) -> Decimal:
    with localcontext() as ctx:
        ctx.prec = PRECISION
        return dirty_price(cf, y) - Decimal(cf.accrued)


def closed_form_par_bond(coupon_rate: float, y: float, freq: int, n_periods: int) -> Decimal:
    """Textbook annuity formula for a bond priced on a coupon date."""
    with localcontext() as ctx:
        ctx.prec = PRECISION
        c = Decimal(coupon_rate) / freq * 100
        r = Decimal(y) / freq
        if r == 0:
            return c * n_periods + 100
        v = (1 + r) ** (-n_periods)
        return c * (1 - v) / r + 100 * v
