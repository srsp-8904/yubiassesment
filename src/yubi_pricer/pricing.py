"""Scalar pricing, risk measures and yield solving.

Yields are nominal annual rates compounded at the bond's coupon frequency
(street convention). Prices are per 100 of principal outstanding at settlement.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .errors import PricingError
from .schedule import CashflowSet

MIN_YIELD_FLOOR = 0.99      # nominal yields at or below -99% are treated as bad input


def dirty_price(cf: CashflowSet, y: float) -> float:
    f = cf.frequency
    if 1.0 + y / f <= 0.0:
        raise PricingError(f"{cf.isin}: yield {y} makes the discount factor undefined")
    log_growth = math.log1p(y / f)
    total = 0.0
    for amt, e in zip(cf.amounts, cf.exponents):
        total += amt * math.exp(-e * log_growth)
    return total


def clean_price(cf: CashflowSet, y: float) -> float:
    return dirty_price(cf, y) - cf.accrued


def _price_and_slope(cf: CashflowSet, y: float) -> tuple[float, float]:
    f = cf.frequency
    g = 1.0 + y / f
    lg = math.log(g)
    p = 0.0
    dp = 0.0
    for amt, e in zip(cf.amounts, cf.exponents):
        disc = math.exp(-e * lg)
        p += amt * disc
        dp += -amt * e * disc / (f * g)
    return p, dp


@dataclass(frozen=True)
class Risk:
    macaulay: float        # years
    modified: float        # years
    convexity: float       # years^2
    dv01: float            # price change per 1bp, per 100 face
    yield_elasticity: float  # %change in dirty price per %change in yield


def risk_measures(cf: CashflowSet, y: float) -> Risk:
    f = cf.frequency
    g = 1.0 + y / f
    lg = math.log(g)
    pv = 0.0
    t_pv = 0.0
    cx = 0.0
    for amt, e in zip(cf.amounts, cf.exponents):
        disc = math.exp(-e * lg)
        v = amt * disc
        pv += v
        t_pv += (e / f) * v
        cx += v * e * (e + 1.0) / (g * g)
    mac = t_pv / pv
    mod = mac / g
    conv = cx / (f * f * pv)
    return Risk(
        macaulay=mac, modified=mod, convexity=conv,
        dv01=mod * pv * 1e-4,
        yield_elasticity=-mod * y,
    )


def yield_from_clean(cf: CashflowSet, clean: float, tol: float = 1e-13,
                     max_iter: int = 200) -> float:
    target = clean + cf.accrued
    if not (clean > 0.0) or not (target > 0.0) or not math.isfinite(target):
        raise PricingError(f"{cf.isin}: clean price {clean} is not a valid positive price")

    floor = -MIN_YIELD_FLOOR

    lo = max(-0.5, floor)
    if dirty_price(cf, lo) < target:
        lo = floor
        if dirty_price(cf, lo) < target:
            raise PricingError(f"{cf.isin}: price {clean} implies a yield below {floor:.2%}")
    hi = 1.0
    while dirty_price(cf, hi) > target:
        hi *= 2.0
        if hi > 1e4:
            raise PricingError(f"{cf.isin}: price {clean} implies an unreasonably high yield")

    y = 0.5 * (lo + hi)
    for _ in range(max_iter):
        p, dp = _price_and_slope(cf, y)
        err = p - target
        if abs(err) <= tol * target:
            return y
        if err > 0.0:
            lo = y
        else:
            hi = y
        step_ok = dp != 0.0
        y_new = y - err / dp if step_ok else 0.5 * (lo + hi)
        if not (lo < y_new < hi):
            y_new = 0.5 * (lo + hi)
        if abs(y_new - y) < 1e-16:
            return y_new
        y = y_new
    raise PricingError(f"{cf.isin}: yield solver did not converge")


def effective_annual(y: float, frequency: int) -> float:
    return (1.0 + y / frequency) ** frequency - 1.0


def nominal_from_effective(eff: float, frequency: int) -> float:
    return frequency * ((1.0 + eff) ** (1.0 / frequency) - 1.0)
