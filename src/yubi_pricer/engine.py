"""End-to-end engine: raw term sheets + market quotes in, priced rows out."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Iterable

import numpy as np

from .batch import OK, BondBatch, ScheduleCache
from .calendars import Calendar
from .curve import ZeroCurve, curve_dirty_price
from .errors import PricingError
from .pricing import effective_annual
from .termsheet import TermSheet

# placeholder yield for rows whose yield is solved later; never reported
_PLACEHOLDER_YIELD = 0.05


@dataclass(frozen=True)
class PricedBond:
    isin: str
    status: str                     # "ok" or an error message
    clean: float = math.nan
    dirty: float = math.nan
    accrued: float = math.nan
    yield_nominal: float = math.nan
    yield_effective: float = math.nan
    macaulay: float = math.nan
    modified: float = math.nan
    convexity: float = math.nan
    dv01: float = math.nan
    yield_elasticity: float = math.nan

    @property
    def ok(self) -> bool:
        return self.status == "ok"


class BondPricingEngine:
    def __init__(self, calendar: Calendar | None = None, curve: ZeroCurve | None = None):
        self.calendar = calendar or Calendar()
        self.curve = curve
        self.cache = ScheduleCache(self.calendar)

    def price(self, raw_bonds: Iterable[dict], settle: date) -> list[PricedBond]:
        """Price every bond; a bad row never stops the others.

        Each dict is a term sheet plus exactly one market quote:
          "yield"        nominal annual yield (decimal)
          "clean_price"  per 100 outstanding
          "spread"       credit spread over the engine's zero curve (decimal)
        """
        raws = list(raw_bonds)
        results: list[PricedBond | None] = [None] * len(raws)
        good: list[int] = []
        cfs = []
        quotes = []   # (kind, value)

        for i, raw in enumerate(raws):
            isin = str(raw.get("isin", f"row{i}"))
            try:
                ts = TermSheet.from_dict(raw)
                cf = self.cache.cashflows(ts, settle)
                quotes.append(self._read_quote(raw, cf))
                cfs.append(cf)
                good.append(i)
            except PricingError as exc:
                results[i] = PricedBond(isin=isin, status=str(exc))

        if good:
            self._price_good(good, cfs, quotes, results)
        return results  # type: ignore[return-value]

    def _read_quote(self, raw: dict, cf) -> tuple[str, float]:
        present = [k for k in ("yield", "clean_price", "spread") if raw.get(k) is not None]
        if len(present) != 1:
            raise PricingError(
                f"{cf.isin}: give exactly one of yield / clean_price / spread, got {present}"
            )
        kind = present[0]
        try:
            value = float(raw[kind])
        except (TypeError, ValueError):
            raise PricingError(f"{cf.isin}: {kind} is not a number") from None
        if not math.isfinite(value):
            raise PricingError(f"{cf.isin}: {kind} is not finite")
        if kind == "spread":
            if self.curve is None:
                raise PricingError(f"{cf.isin}: spread quote needs a zero curve")
            dirty = curve_dirty_price(cf, self.curve, value)
            return "clean_price", dirty - cf.accrued
        return kind, value

    def _price_good(self, good, cfs, quotes, results) -> None:
        batch = BondBatch.from_cashflows(cfs)
        n = batch.size
        has_y = np.array([k == "yield" for k, _ in quotes])
        vals = np.array([v for _, v in quotes], dtype=np.float64)

        # a yield outside the discount-factor domain would poison the whole
        # vector call, so flag those rows and give them a harmless value
        y_try = np.where(has_y, vals, _PLACEHOLDER_YIELD)
        domain_bad = (1.0 + y_try / batch.freq) <= 0.0
        y_try = np.where(domain_bad, _PLACEHOLDER_YIELD, y_try)

        clean = np.where(has_y, batch.clean(y_try), vals)
        solved, status = batch.solve_yields(clean)
        y = np.where(has_y, y_try, solved)
        status = np.where(domain_bad, 2, status)

        ok = (status == OK) & np.isfinite(y)
        y_safe = np.where(ok, y, _PLACEHOLDER_YIELD)
        risk = batch.risk(y_safe)
        dirty = clean + batch.accrued

        for k, i in enumerate(good):
            isin = batch.isins[k]
            if not ok[k]:
                results[i] = PricedBond(isin=isin, status="yield/price outside solvable range")
                continue
            results[i] = PricedBond(
                isin=isin, status="ok",
                clean=float(clean[k]), dirty=float(dirty[k]), accrued=float(batch.accrued[k]),
                yield_nominal=float(y[k]),
                yield_effective=effective_annual(float(y[k]), cfs[k].frequency),
                macaulay=float(risk["macaulay"][k]), modified=float(risk["modified"][k]),
                convexity=float(risk["convexity"][k]), dv01=float(risk["dv01"][k]),
                yield_elasticity=float(risk["yield_elasticity"][k]),
            )
