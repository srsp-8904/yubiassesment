"""Vectorised pricing over many bonds.

Cash flows for all bonds are flattened into contiguous arrays. A bond owns the
slice offsets[i]:offsets[i+1]. Pricing is one exp() over the whole array and a
segmented sum, so the cost is linear in total cash flows and independent of
how the bonds are ordered.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

import numpy as np

from .calendars import Calendar
from .errors import PricingError
from .schedule import CashflowSet, Period, build_schedule, cashflows
from .termsheet import TermSheet

OK = 0
ERR_NOT_BRACKETED = 1
ERR_BAD_INPUT = 2


class ScheduleCache:
    """Schedules depend only on the term sheet, so build each one once."""

    def __init__(self, calendar: Calendar | None = None):
        self.calendar = calendar or Calendar()
        self._store: dict[TermSheet, list[Period]] = {}

    def get(self, ts: TermSheet) -> list[Period]:
        periods = self._store.get(ts)
        if periods is None:
            periods = build_schedule(ts, self.calendar)
            self._store[ts] = periods
        return periods

    def cashflows(self, ts: TermSheet, settle: date) -> CashflowSet:
        return cashflows(ts, self.get(ts), settle)

    def __len__(self):
        return len(self._store)


@dataclass(frozen=True)
class BondBatch:
    isins: tuple[str, ...]
    amounts: np.ndarray        # (M,)
    exponents: np.ndarray      # (M,)
    owner: np.ndarray          # (M,) bond index of each flow
    offsets: np.ndarray        # (N,) start of each bond's slice
    freq: np.ndarray           # (N,)
    accrued: np.ndarray        # (N,)

    @property
    def size(self) -> int:
        return len(self.isins)

    @classmethod
    def from_cashflows(cls, sets: Sequence[CashflowSet]) -> "BondBatch":
        if not sets:
            raise PricingError("empty batch")
        counts = np.fromiter((len(s.pay_dates) for s in sets), dtype=np.int64, count=len(sets))
        offsets = np.zeros(len(sets), dtype=np.int64)
        np.cumsum(counts[:-1], out=offsets[1:])
        amounts = np.fromiter((a for s in sets for a in s.amounts), dtype=np.float64)
        exps = np.fromiter((e for s in sets for e in s.exponents), dtype=np.float64)
        return cls(
            isins=tuple(s.isin for s in sets),
            amounts=amounts,
            exponents=exps,
            owner=np.repeat(np.arange(len(sets)), counts),
            offsets=offsets,
            freq=np.array([s.frequency for s in sets], dtype=np.float64),
            accrued=np.array([s.accrued for s in sets], dtype=np.float64),
        )

    @classmethod
    def from_termsheets(cls, sheets: Sequence[TermSheet], settle: date,
                        cache: ScheduleCache | None = None) -> "BondBatch":
        cache = cache or ScheduleCache()
        return cls.from_cashflows([cache.cashflows(ts, settle) for ts in sheets])

    # ---- pricing -------------------------------------------------------

    def dirty(self, y: np.ndarray) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        growth = 1.0 + y / self.freq
        if np.any(growth <= 0.0) or not np.all(np.isfinite(growth)):
            raise PricingError("yield out of range for at least one bond in the batch")
        lg = np.log(growth)[self.owner]
        terms = self.amounts * np.exp(-self.exponents * lg)
        return np.add.reduceat(terms, self.offsets)

    def clean(self, y: np.ndarray) -> np.ndarray:
        return self.dirty(y) - self.accrued

    def risk(self, y: np.ndarray) -> dict[str, np.ndarray]:
        y = np.asarray(y, dtype=np.float64)
        f = self.freq
        g = 1.0 + y / f
        lg = np.log(g)[self.owner]
        e = self.exponents
        v = self.amounts * np.exp(-e * lg)
        pv = np.add.reduceat(v, self.offsets)
        t_pv = np.add.reduceat(v * (e / f[self.owner]), self.offsets)
        cx = np.add.reduceat(v * e * (e + 1.0), self.offsets) / (g * g)
        mac = t_pv / pv
        mod = mac / g
        return {
            "macaulay": mac,
            "modified": mod,
            "convexity": cx / (f * f * pv),
            "dv01": mod * pv * 1e-4,
            "yield_elasticity": -mod * y,
        }

    # ---- yield solving ---------------------------------------------------

    def solve_yields(self, clean: np.ndarray, tol: float = 1e-12,
                     max_iter: int = 100) -> tuple[np.ndarray, np.ndarray]:
        """Safeguarded Newton (bisection fallback) for every bond at once.

        Returns (yields, status). Rows that cannot be solved get NaN and a
        non-zero status instead of failing the whole batch.
        """
        n = self.size
        clean = np.asarray(clean, dtype=np.float64)
        target = clean + self.accrued
        status = np.full(n, OK, dtype=np.int8)
        bad = ~np.isfinite(target) | (target <= 0.0) | ~(clean > 0.0)
        status[bad] = ERR_BAD_INPUT
        safe_target = np.where(bad, 1.0, target)

        f = self.freq
        floor = -0.99

        def price_slope(y):
            g = 1.0 + y / f
            lg = np.log(g)[self.owner]
            d = self.amounts * np.exp(-self.exponents * lg)
            p = np.add.reduceat(d, self.offsets)
            dp = np.add.reduceat(-d * self.exponents, self.offsets) / (f * g)
            return p, dp

        lo = np.maximum(-0.5, floor)
        p_lo = self.dirty(lo)
        lo = np.where(p_lo < safe_target, floor, lo)
        status[(self.dirty(lo) < safe_target) & ~bad] = ERR_NOT_BRACKETED

        hi = np.ones(n)
        for _ in range(14):
            need = self.dirty(hi) > safe_target
            if not need.any():
                break
            hi = np.where(need, hi * 2.0, hi)
        status[(self.dirty(hi) > safe_target) & ~bad] = ERR_NOT_BRACKETED

        live = status == OK
        y = 0.5 * (lo + hi)
        done = ~live
        for _ in range(max_iter):
            p, dp = price_slope(y)
            err = p - safe_target
            done = done | (np.abs(err) <= tol * safe_target)
            if done.all():
                break
            lo = np.where(~done & (err > 0.0), y, lo)
            hi = np.where(~done & (err <= 0.0), y, hi)
            with np.errstate(divide="ignore", invalid="ignore"):
                y_new = y - err / dp
            outside = ~np.isfinite(y_new) | (y_new <= lo) | (y_new >= hi)
            y_new = np.where(outside, 0.5 * (lo + hi), y_new)
            y = np.where(done, y, y_new)
        else:
            p, _ = price_slope(y)
            late = np.abs(p - safe_target) <= tol * safe_target
            status[~(done | late)] = ERR_NOT_BRACKETED

        y = np.where(status == OK, y, np.nan)
        return y, status
