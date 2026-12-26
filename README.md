# Edge Factory: adversarial validation for trading strategies

Most backtests lie. This is the machinery I use to make them confess.

Built for my own trading platform (FCP) after an audit of its live trades found
19 cents of gross profit against $11 of fees, and a mean-reversion strategy that
looked promising in a close-only backtest turned out to lose 2.9% per trade once
intrabar fills and costs were simulated (17 of 18 parameter settings negative).
Every strategy candidate now has to survive this gauntlet before a dollar
touches it. Five of six families died here. Good.

The code was written by AI coding agents under my direction, and is checked by
`smoke_test.py`.

## What's inside
| Module | What it does |
|---|---|
| `rt_stats.py` | Probabilistic & **Deflated Sharpe Ratio** (penalizes your trial count), block bootstrap P(mean>0) |
| `rt_cv.py` | Purged K-Fold + **Combinatorial Purged Cross-Validation** — a distribution of out-of-sample paths, not one cherry-pickable split |
| `rt_costs.py` | Cost-fragility sweep + breakeven-cost finder ("your edge dies at N bps") |
| `research_budget.py` | Logs EVERY trial you run; feeds DSR deflation so p-hacking self-penalizes |
| `breakers.py` | Runtime risk: latched drawdown breaker, correlation monitor, hard ruin floor |
| `decay_monitor.py` | CUSUM detection of live edge decay — demote a sleeve before it bleeds |
| `combine.py` | Inverse-vol risk parity + vol targeting + fractional Kelly, with a diversification check (the book must beat its best sleeve) |

## Run it (no network needed)
```
pip install numpy
python3 smoke_test.py    # -> ALL PASS
```

## Research decision · What would disqualify a strategy?

The original close-only simulation hid the cost of trading within each bar. With simulated intrabar fills and costs, 17 of 18 parameter settings were negative. Selecting the best of those settings would give a single favorable result disproportionate weight.

**Decision.** Record the number of trials, separate training and evaluation windows, and stress costs. For the surviving trend candidate, the paper evaluation also required comparison with a volatility-targeted benchmark. A positive absolute return alone would have accepted a candidate that lagged by 19.2 percentage points.

**Verification boundary.** All 34 checks in [smoke_test.py](smoke_test.py) passed in a local run with NumPy 2.3.5 on revision [ab50e8f](https://github.com/DanielAPayne/edge-factory-showcase/commit/ab50e8f7da24f4f716533de9255d1fd25a7d2dce). They cover properties such as disjoint folds and breaker behavior. They do not reproduce the historical returns or establish future profitability.

## The point
A validation pipeline is only honest if it can kill things you wanted to be true.
This one rejected: a directional ML family (live-verified unprofitable), a
mean-reversion family (backtest artifact), an order-book microstructure signal
(real, but eaten by adverse selection + costs), and a carry strategy (real
mechanism, wrong regime — now behind an automated regime tripwire). It passed
exactly one in backtests: a vol-targeted trend ensemble, robust across
parameters, assets and sub-periods. That one then ran for about 110 days on
paper with its parameters locked, and its pre-registered evaluation found
+16.9% against +36.1% for volatility-targeted buy and hold. The rule said don't
fund it, so it isn't funded. That is the gauntlet working, not failing.

If you want this discipline applied to your strategy before your capital finds
out the hard way, that's literally my job: see my profile.

MIT licensed (see `LICENSE`). No warranties, least of all about your P&L.
