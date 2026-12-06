# Yubi challenge – Problem 1: High-Precision Bond Pricing Engine

A deterministic bond pricing engine for Indian-market style instruments (G-Secs, NCDs,
zero-coupon and amortizing bonds). It turns term sheets plus market quotes into prices,
yields, accrued interest and risk numbers, and it can reprice a whole book in milliseconds.

## Run it

One command, builds and runs end to end on the sample data (a few seconds):

```
docker build -t yubi-pricer . && docker run --rm yubi-pricer
```

Without Docker (Python 3.11 or 3.12):

```
pip install -r requirements.txt
make run
```

`make test` runs the test suite (59 tests, about 2 seconds). `make bench` reruns the
benchmarks and rewrites `docs/benchmark_results.json`. The Docker build also runs the tests,
so an image only exists if they pass.

## What the demo does

1. Generates a small deterministic sample book (`data/`), prices it, and writes `out/prices.csv`.
2. Fits a price-elasticity-of-demand curve on sample book-building orders.
3. Runs a 20,000-bond throughput check.

## Pricing your own bonds

```
python -m yubi_pricer price --termsheets bonds.json --settle 2026-12-07 \
       --curve curve.csv --out out/prices.csv
```

`bonds.json` is a list of objects. Required: `isin`, `issue_date`, `maturity`
(YYYY-MM-DD), `coupon_rate` (decimal, 0.0875 = 8.75%). Optional: `frequency` (1, 2, 4, 12;
default 2), `day_count` (`ACT/365F`, `ACT/360`, `30/360US`, `30E/360`, `ACT/ACT-ISDA`,
`ACT/ACT-ICMA`), `bdc` (`FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING`, `UNADJUSTED`),
`eom`, and `amortization` (list of `{date, fraction}` on coupon dates).

Each bond carries exactly one quote: `yield` (nominal annual, compounded at the coupon
frequency), `clean_price` (per 100 outstanding), or `spread` over the zero curve in
`curve.csv` (`tenor_years,zero_rate`, continuously compounded). A bad row gets an error
message in the `status` column; the rest of the book is still priced. Exit code is 1 if any
row failed.

## Layout

```
src/yubi_pricer/
  daycount.py    day-count conventions
  calendars.py   business-day adjustment, month arithmetic
  termsheet.py   term sheet model + validation
  schedule.py    coupon schedule (stubs, EOM, amortization) -> cash flows
  pricing.py     scalar price / yield / duration / convexity / DV01
  batch.py       vectorised pricing and yield solving over many bonds
  curve.py       zero curve and spread pricing
  demand.py      price elasticity of demand (log-log fit)
  engine.py      term sheets + quotes -> priced rows, with per-row errors
  reference.py   60-digit Decimal oracle used by the tests
  cli.py         demo / price / benchmark commands
tests/           unit, edge-case and invariant tests
```

## Flow

```
term sheet --validate--> schedule (cached per bond) --settle date--> cash flows + accrued
     |                                                                    |
     |                                          flatten all bonds into numpy arrays
     v                                                                    v
 market quote (yield | clean price | spread) -------> vectorised price / yield solve / risk
                                                                          |
                                                              one result row per bond
```

## Conventions worth knowing

- Yield is a street-convention nominal yield. The first period is discounted by
  `days(settle, next coupon) / days in period`, which reproduces Excel's `PRICE`
  (checked in the tests against the documented example, 94.63436162).
- Prices and accrued interest are per 100 of principal still outstanding at settlement.
- A coupon whose scheduled date is on or before settlement has already been paid.
- Business-day adjustment moves payment dates. Yield pricing uses the unadjusted
  periods (street convention); curve pricing discounts at the adjusted payment dates.
- Not covered: ex-coupon periods, floating-rate, callable or puttable bonds.
