"""Command line entry points: demo, price, benchmark."""
from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

from .batch import BondBatch, ScheduleCache
from .calendars import Calendar
from .curve import ZeroCurve
from .demand import fit_demand
from .engine import BondPricingEngine, PricedBond
from .sample_data import (DEFAULT_SETTLE, generate_bonds, india_fixed_holidays,
                          sample_curve_rows, sample_orders, write_sample_files)
from .termsheet import TermSheet, parse_date

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
OUT_DIR = Path(__file__).resolve().parents[2] / "out"

FIELDS = ["isin", "status", "clean", "dirty", "accrued", "yield_nominal", "yield_effective",
          "macaulay", "modified", "convexity", "dv01", "yield_elasticity"]


def _calendar() -> Calendar:
    return Calendar(india_fixed_holidays(2018, 2045))


def _default_curve() -> ZeroCurve:
    rows = sample_curve_rows()
    return ZeroCurve(tuple(t for t, _ in rows), tuple(r for _, r in rows))


def write_results(rows: list[PricedBond], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        for r in rows:
            w.writerow([getattr(r, f) if f in ("isin", "status") else f"{getattr(r, f):.10f}"
                        for f in FIELDS])


def cmd_price(args) -> int:
    raws = json.loads(Path(args.termsheets).read_text())
    curve = ZeroCurve.from_csv(args.curve) if args.curve else None
    engine = BondPricingEngine(_calendar(), curve)
    rows = engine.price(raws, parse_date(args.settle))
    out = Path(args.out)
    write_results(rows, out)
    bad = sum(not r.ok for r in rows)
    print(f"priced {len(rows) - bad}/{len(rows)} bonds -> {out}")
    return 0 if bad == 0 else 1


def bench_once(n: int, seed: int = 21, repeats: int = 5) -> dict:
    cal = _calendar()
    raws = generate_bonds(n, seed=seed, with_spreads=False)
    sheets = [TermSheet.from_dict(r) for r in raws]
    ys = np.array([r.get("yield", 0.08) for r in raws])
    quoted_clean = np.array([r.get("clean_price", 100.0) for r in raws])

    cache = ScheduleCache(cal)
    t0 = time.perf_counter()
    cfs = [cache.cashflows(ts, DEFAULT_SETTLE) for ts in sheets]
    t_build = time.perf_counter() - t0

    t0 = time.perf_counter()
    batch = BondBatch.from_cashflows(cfs)
    t_pack = time.perf_counter() - t0

    price_times, solve_times = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        batch.clean(ys)
        price_times.append(time.perf_counter() - t0)
    for _ in range(repeats):
        t0 = time.perf_counter()
        solved, status = batch.solve_yields(quoted_clean)
        solve_times.append(time.perf_counter() - t0)

    # per-bond latency of the scalar path, for a latency percentile
    from .pricing import dirty_price
    lat = []
    for cf, y in list(zip(cfs, ys))[:min(n, 5000)]:
        t0 = time.perf_counter_ns()
        dirty_price(cf, float(y))
        lat.append(time.perf_counter_ns() - t0)
    lat.sort()

    def pct(p):
        return lat[min(len(lat) - 1, int(p * len(lat)))] / 1000.0

    best_price = min(price_times)
    best_solve = min(solve_times)
    return {
        "n_bonds": n,
        "n_cashflows": int(batch.amounts.size),
        "schedule_build_s": t_build,
        "schedule_build_bonds_per_s": n / t_build,
        "pack_s": t_pack,
        "price_s": best_price,
        "price_bonds_per_s": n / best_price,
        "solve_s": best_solve,
        "solve_bonds_per_s": n / best_solve,
        "solve_failures": int((status != 0).sum()),
        "scalar_p50_us": pct(0.50),
        "scalar_p99_us": pct(0.99),
        "scalar_max_us": lat[-1] / 1000.0,
    }


def print_bench(res: dict) -> None:
    print(f"  bonds={res['n_bonds']:,}  cashflows={res['n_cashflows']:,}")
    print(f"  schedule build (cold, once per bond): {res['schedule_build_s']:.2f}s "
          f"({res['schedule_build_bonds_per_s']:,.0f} bonds/s)")
    print(f"  batch price from yield (hot path):     {res['price_s'] * 1000:.1f} ms "
          f"({res['price_bonds_per_s']:,.0f} bonds/s)")
    print(f"  batch yield solve from price:          {res['solve_s'] * 1000:.1f} ms "
          f"({res['solve_bonds_per_s']:,.0f} bonds/s), failures={res['solve_failures']}")
    print(f"  scalar path latency: p50={res['scalar_p50_us']:.1f}us "
          f"p99={res['scalar_p99_us']:.1f}us max={res['scalar_max_us']:.1f}us")


def cmd_benchmark(args) -> int:
    print(f"python {platform.python_version()}  numpy {np.__version__}  "
          f"{platform.machine()}  cpus={__import__('os').cpu_count()}")
    results = []
    for n in args.sizes:
        print(f"benchmark n={n}")
        res = bench_once(n)
        print_bench(res)
        results.append(res)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(results, indent=2))
    return 0


def cmd_demo(args) -> int:
    """Runs the whole pipeline on generated sample data. Finishes in seconds."""
    print("== 1. term sheets + market quotes -> prices ==")
    write_sample_files(DATA_DIR)
    raws = json.loads((DATA_DIR / "sample_termsheets.json").read_text())
    curve = ZeroCurve.from_csv(DATA_DIR / "sample_curve.csv")
    engine = BondPricingEngine(_calendar(), curve)
    rows = engine.price(raws, DEFAULT_SETTLE)
    write_results(rows, OUT_DIR / "prices.csv")
    ok = [r for r in rows if r.ok]
    print(f"settlement {DEFAULT_SETTLE}, priced {len(ok)}/{len(rows)} bonds -> out/prices.csv")
    print(f"{'isin':<14}{'clean':>10}{'accrued':>10}{'yield%':>9}{'mod.dur':>9}{'dv01':>8}")
    for r in ok[:8]:
        print(f"{r.isin:<14}{r.clean:>10.4f}{r.accrued:>10.4f}"
              f"{r.yield_nominal * 100:>9.3f}{r.modified:>9.3f}{r.dv01:>8.4f}")

    print("\n== 2. price elasticity of demand from book-building orders ==")
    orders = sample_orders()
    fit = fit_demand([p for p, _ in orders], [q for _, q in orders])
    print(f"orders={fit.n}  elasticity={fit.elasticity:.3f} "
          f"(95% CI {fit.ci_low:.3f} .. {fit.ci_high:.3f})  R2={fit.r_squared:.3f}")
    print(f"price that just covers an issue of 52,000 lakh: {fit.clearing_price(52000.0):.3f}")

    print("\n== 3. throughput check ==")
    res = bench_once(args.bench_size, repeats=3)
    print_bench(res)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "demo_benchmark.json").write_text(json.dumps(res, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="yubi_pricer", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("demo", help="run everything on sample data")
    d.add_argument("--bench-size", type=int, default=20000)
    d.set_defaults(fn=cmd_demo)

    pr = sub.add_parser("price", help="price a JSON file of term sheets")
    pr.add_argument("--termsheets", required=True)
    pr.add_argument("--settle", required=True, help="YYYY-MM-DD")
    pr.add_argument("--curve", help="CSV with tenor_years,zero_rate (needed for spread quotes)")
    pr.add_argument("--out", default="out/prices.csv")
    pr.set_defaults(fn=cmd_price)

    b = sub.add_parser("benchmark", help="throughput and latency numbers")
    b.add_argument("--sizes", type=int, nargs="+", default=[10000, 100000])
    b.add_argument("--json")
    b.set_defaults(fn=cmd_benchmark)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
