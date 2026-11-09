"""SLEEVE CANDIDATE: cross-sectional momentum (dollar-neutral). Diversifies away from
trend's crypto-beta — driver is RELATIVE value, not market direction.

TRAP (the XS-mom analog of "don't trust close-only backtests"): SURVIVORSHIP BIAS.
Ranking today's liquid coins over history implicitly knows which survived. Mitigate with a
point-in-time / listing-aware universe and NaN-pad pre-listing. The warning below is loud
on purpose. Treat backtest Sharpe as an UPPER bound until run on a point-in-time universe.

No-lookahead: weights set at t from momentum through t, applied to t->t+1 return."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from rt_stats import evaluate, sharpe
from rt_cv import oos_summary
from rt_costs import cost_sweep, breakeven_cost
import research_budget as rb

SLEEVE = "xsmom"


def backtest_xsmom(closes, lookback=30, q=0.2, cost_bps=20, target_vol=0.40,
                   vt_window=20, w_cap=2.0):
    """closes: (T,N) array, NaN before listing. Returns daily sleeve return series (len T)."""
    closes = np.asarray(closes, float)
    T, N = closes.shape
    rets = np.full((T, N), np.nan)
    rets[1:] = closes[1:] / closes[:-1] - 1
    W = np.zeros((T, N))
    for t in range(lookback, T - 1):
        mom = closes[t] / closes[t - lookback] - 1
        valid = np.isfinite(mom) & np.isfinite(rets[t + 1]) & np.isfinite(closes[t])
        ids = np.where(valid)[0]
        if ids.size < 6:
            continue
        order = ids[np.argsort(mom[ids])]
        nsel = max(1, int(q * ids.size))
        longs, shorts = order[-nsel:], order[:nsel]
        W[t, longs] = 0.5 / nsel
        W[t, shorts] = -0.5 / nsel
    raw = np.concatenate([[0.0], np.nansum(W[:-1] * np.nan_to_num(rets[1:]), axis=1)])
    turn = np.concatenate([[0.0], np.abs(np.diff(W, axis=0)).sum(axis=1)])
    net = raw - turn * (cost_bps / 1e4)
    scal = np.ones(T)
    for t in range(T):
        past = net[max(0, t - vt_window):t]
        if past.size >= 5:
            v = past.std(ddof=1) * np.sqrt(252)
            scal[t] = min(w_cap, target_vol / v) if v > 0 else 1.0
    return net * scal


def run(closes=None, symbols=None):
    print("=" * 70, "\nXS-MOMENTUM CANDIDATE", "\n" + "=" * 70)
    print("!! SURVIVORSHIP-BIAS WARNING: backtest Sharpe is an UPPER bound unless the")
    print("   universe is point-in-time. Verify on listing-aware data before promotion.\n")
    if closes is None:
        from rt_data import closes_matrix
        symbols = symbols or ["BTC-USD", "ETH-USD", "SOL-USD", "AVAX-USD", "LINK-USD",
                              "DOT-USD", "ADA-USD", "MATIC-USD", "ATOM-USD", "LTC-USD",
                              "XRP-USD", "DOGE-USD", "NEAR-USD", "APT-USD", "ARB-USD"]
        closes, symbols = closes_matrix(symbols, days=1100)

    grid = [(L, q) for L in (20, 30, 60, 90) for q in (0.15, 0.2, 0.3)]
    best = None
    for L, q in grid:
        r = backtest_xsmom(closes, lookback=L, q=q, cost_bps=20)
        sr_pp = sharpe(r, 1)  # per-period for the budget
        rb.log_trial(SLEEVE, {"lookback": L, "q": q, "cost_bps": 20}, sr_pp, np.isfinite(r).sum())
        if best is None or sr_pp > best[0]:
            best = (sr_pp, L, q, r)
    _, L, q, r = best
    print(f"selected: lookback={L}  q={q}   (chosen by best per-period Sharpe across grid)")

    ts = rb.trial_sharpes(SLEEVE)
    ev = evaluate(r, trial_sharpes=ts, label=f"xsmom L{L} q{q}")
    print("\nfull-sample:", {k: round(v, 4) if isinstance(v, float) else v
                             for k, v in ev.items()})
    print("CPCV OOS  :", oos_summary(r))
    sweep = cost_sweep(lambda c: backtest_xsmom(closes, L, q, c))
    print("cost sweep:", sweep["at_realistic"], "survives:", sweep["survives_realistic"])
    print("breakeven cost (bps):", breakeven_cost(lambda c: backtest_xsmom(closes, L, q, c)))
    _verdict(ev, sweep)
    return r


def _verdict(ev, sweep):
    gates = {"DSR>0.95": ev["dsr"] > 0.95,
             "bootstrap P>0.80": ev["p_mean_pos"] >= 0.80,
             "survives realistic cost": sweep["survives_realistic"],
             "ann_sharpe>0": ev["ann_sharpe"] > 0}
    print("\nGATES:", gates)
    print("VERDICT:", "PASS -> draft frozen spec" if all(gates.values())
          else "REJECT (do not deploy capital)")


if __name__ == "__main__":
    run()
