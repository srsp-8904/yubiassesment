**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** S.R.S.Praneeth
**Institution & Roll Identifier:** VIT-AP University | 23BCE8904
**GitHub Repository Link:** https://github.com/srsp-8904/yubiassesment
**Target Commit Hash:** 6c328965ee6865065e1887e6cc316736d6038e9a

## 1. Problem Definition
Price bonds deterministically from term sheets and market quotes: schedules, day counts, accrued interest, price/yield conversion, risk measures and curve pricing, fast enough to reprice a whole book on every tick. I read "price elasticity of demand" two ways: bond price against yield, and investor order size against price in book-building.

## 2. Solution Approach with use case
Use case: a desk holds 100,000 NCDs and G-Secs and gets yield, price or spread quotes all day.
1. Load term sheets (JSON), zero curve (CSV), holidays.
2. Validate each term sheet; build and cache its schedule once.
3. For a settlement date, reduce schedules to cash flows, discount exponents and accrued interest.
4. Price all quotes in one vectorised pass; invert price quotes to yields in one vectorised solve.
5. Output clean/dirty/accrued, yields, durations, convexity, DV01, yield elasticity and a status per row.
6. Fit demand elasticity from orders, with a confidence interval and the issue-clearing price.

Trade-offs: float64/numpy in the hot path with a Decimal oracle in tests (Decimal is about 520x slower per bond); bad rows are reported, not raised, so one bad ISIN cannot stop a book.

## 3. User Interface Design
CLI only: `price` writes one CSV row per bond; `demo` runs everything on sample data.

## 4. System Architecture & Technical Approach
Dirty P(y) = sum_j CF_j (1 + y/f)^-(w + j), with w = days(settle, next coupon) / days in period. This street convention reproduces Excel's PRICE (94.63436162 on its documented example). Clean = dirty - accrued. Price falls strictly with yield, so the root is unique; Newton steps stay inside a bisection bracket. Curve pricing uses linear zero rates, DF = exp(-z t), a continuous spread and adjusted payment dates. Demand is q = A p^-e, fitted by OLS on logs with a t-based 95% interval.

All cash flows of all bonds sit in flat numpy arrays, summed per bond with `np.add.reduceat`: linear cost, independent of bond order. Schedules are built backwards from maturity so stubs land at the front and the roll day survives short months. Supported: six day counts (ACT/365F, ACT/360, 30/360US, 30E/360, ACT/ACT ISDA and ICMA), three business-day rules, EOM, bullet, zero-coupon and amortizing bonds.

## 5. Invariants, Concurrency & Edge Conditions
Invariants (59 tests):
- A par bond on a coupon date prices at 100 for every frequency and bond-basis day count; zero-coupon matches its closed form.
- Price falls strictly with yield; yield round trip within 1e-9.
- Principal sums to 100; accrued lies in [0, coupon]; clean + accrued = dirty.
- Scalar and batch results match a 60-digit Decimal reference to 1e-13 / 1e-12 relative.
- Repeated runs are bit-identical; shuffling the batch changes nothing beyond 1e-13.
- A bad row gets an error and never alters other rows.

Edge cases: month-end rolls, stubs, leap days, holidays, Modified Following across months, off-grid amortization, settlement at maturity, negative yields, NaN or negative prices, two quotes on one bond.

## 6. Empirical Benchmarks & Performance Metrics
Environment: 1 vCPU x86_64, Python 3.12.3, numpy 1.26.4. Data: seeded synthetic book (G-Sec, NCD, zero, amortizing; yields 6-14%); settlement 2026-12-07; fixed-date holidays only.

| Bonds | Cash flows | Schedule build (once) | Reprice | Yield solve |
|---|---|---|---|---|
| 10,000 | 269,140 | 1.52 s | 2.7 ms | 48.7 ms |
| 100,000 | 2,665,674 | 16.6 s | 26.7 ms | 541.7 ms |

About 3.7M bonds/s repricing, 185k/s solving, linear scaling. Scalar latency: p50 2.8 us, p99 16.1 us.

## 7. Trade-Off Analysis & Scalability Limits
Trade-offs: memory for speed (cached schedules); float64 speed against exactness (oracle-bounded); per-row errors against fail-fast.

At 10x (1M bonds, 27M flows) schedule construction dominates at roughly 166 s of single-core Python, followed by about 650 MB of arrays and 5.4 s of solving. Remedy: build schedules in a worker pool, persist them in columnar storage keyed by term-sheet hash, and shard by ISIN across processes. Not covered: ex-coupon periods, floating or callable bonds, official holiday calendars.

## 8. AI Assistance Audit Log
Tools: Claude (Anthropic) for scaffolding and first drafts; Antigravity IDE for git. All generated code was reviewed and tested.

Flaws found in AI-generated code:
1. The first yield-solver bracket floor scaled with frequency (-0.99 x f), silently accepting yields near -198% on semi-annual bonds. `test_solver_rejects_impossible_prices` exposed it; the floor is now -99% nominal.
2. A negative clean price passed validation when accrued interest made the dirty price positive, so the batch solver reported "not bracketed" instead of "bad input". `test_one_bad_row_does_not_poison_the_batch` caught it; clean > 0 is now checked explicitly.
