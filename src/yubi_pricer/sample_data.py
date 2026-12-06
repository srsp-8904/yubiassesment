"""Deterministic sample market data for the demo and benchmarks.

Everything here is generated from a seeded RNG; nothing is looked up at
pricing time, so the engine never sees these values except as ordinary input.
"""
from __future__ import annotations

import json
import random
import string
from datetime import date, timedelta
from pathlib import Path

from .calendars import add_months

DEFAULT_SETTLE = date(2026, 12, 7)
_ALNUM = string.ascii_uppercase + string.digits


def india_fixed_holidays(first_year: int, last_year: int) -> list[date]:
    fixed = [(1, 26), (8, 15), (10, 2), (12, 25)]
    return [date(y, m, d) for y in range(first_year, last_year + 1) for m, d in fixed]


def _isin(rng: random.Random) -> str:
    return "INE" + "".join(rng.choice(_ALNUM) for _ in range(9))


def generate_bonds(n: int, seed: int = 7, settle: date = DEFAULT_SETTLE,
                   with_spreads: bool = True) -> list[dict]:
    rng = random.Random(seed)
    bonds = []
    for _ in range(n):
        kind = rng.choices(["gsec", "ncd", "zero", "amortizing"], weights=[25, 45, 10, 20])[0]
        years_left = rng.uniform(0.6, 14.0)
        age_months = rng.randint(1, 72)
        maturity = settle + timedelta(days=int(years_left * 365))
        issue = add_months(settle, -age_months)
        if kind == "gsec":
            bond = dict(coupon_rate=round(rng.uniform(0.055, 0.0825), 4), frequency=2,
                        day_count="30/360US", bdc="FOLLOWING")
        elif kind == "ncd":
            bond = dict(coupon_rate=round(rng.uniform(0.08, 0.125), 4),
                        frequency=rng.choice([1, 2, 4, 12]),
                        day_count=rng.choice(["ACT/365F", "ACT/ACT-ICMA", "30E/360"]),
                        bdc=rng.choice(["FOLLOWING", "MODIFIED_FOLLOWING"]),
                        eom=rng.random() < 0.3)
        elif kind == "zero":
            bond = dict(coupon_rate=0.0, frequency=rng.choice([1, 2]),
                        day_count="ACT/365F", bdc="FOLLOWING")
        else:
            bond = dict(coupon_rate=round(rng.uniform(0.085, 0.115), 4), frequency=4,
                        day_count="ACT/365F", bdc="MODIFIED_FOLLOWING")
        bond.update(isin=_isin(rng), issue_date=issue.isoformat(), maturity=maturity.isoformat())

        if kind == "amortizing":
            # equal quarterly repayments over the last four coupon dates before maturity
            tail = [add_months(maturity, -3 * k, roll_day=maturity.day) for k in (1, 2, 3)]
            tail = [d for d in tail if d > issue]
            bond["amortization"] = [{"date": d.isoformat(), "fraction": 0.2} for d in tail]

        roll = rng.random()
        if roll < 0.5:
            bond["yield"] = round(rng.uniform(0.06, 0.14), 5)
        elif roll < 0.8 or not with_spreads:
            bond["clean_price"] = round(rng.uniform(88.0, 108.0), 4)
        else:
            bond["spread"] = round(rng.uniform(0.005, 0.045), 5)
        bonds.append(bond)
    return bonds


def sample_curve_rows() -> list[tuple[float, float]]:
    """A plausible upward-sloping INR zero curve."""
    return [(0.25, 0.0610), (0.5, 0.0625), (1.0, 0.0640), (2.0, 0.0660),
            (3.0, 0.0675), (5.0, 0.0695), (7.0, 0.0710), (10.0, 0.0720),
            (15.0, 0.0730), (30.0, 0.0735)]


def sample_orders(seed: int = 11, n: int = 40, true_elasticity: float = 2.4) -> list[tuple[float, float]]:
    """Synthetic book-building orders: (price per 100, order size in lakh)."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        p = rng.uniform(92.0, 108.0)
        q = 5.0e4 * (p / 100.0) ** (-true_elasticity) * rng.lognormvariate(0.0, 0.10)
        rows.append((round(p, 3), round(q, 2)))
    return rows


def write_sample_files(out_dir: Path, n: int = 30) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sample_termsheets.json").write_text(
        json.dumps(generate_bonds(n, seed=3), indent=2) + "\n")
    with open(out_dir / "sample_curve.csv", "w") as fh:
        fh.write("tenor_years,zero_rate\n")
        for t, r in sample_curve_rows():
            fh.write(f"{t},{r}\n")
    with open(out_dir / "sample_orders.csv", "w") as fh:
        fh.write("price,quantity\n")
        for p, q in sample_orders():
            fh.write(f"{p},{q}\n")
