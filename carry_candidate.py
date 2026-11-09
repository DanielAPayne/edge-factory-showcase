"""SLEEVE CANDIDATE: cash-and-carry funding harvest (market-neutral). Long spot / short perp
when funding is positive enough to clear cost. Price P&L cancels across legs; you earn funding.
Highest Sharpe / lowest beta of the three sleeves -> best route to capital-EFFICIENT income.

CRITICAL CAVEAT — the backtest LIES about tails. It captures funding cleanly but CANNOT model:
  - exchange / counterparty failure (the dominant real risk)
  - liquidation of the short-perp leg in a violent up-move if margin buffer too thin
  - basis blow-out / funding sign-flip whipsaw
So a 3.0 backtest Sharpe is NOT 3.0 of safe return. Size with conservative leverage + a fat
margin buffer; treat tail as fat and non-Gaussian. LIVE VENUE is OPEN (Drift / Hyperliquid).

No-lookahead: position at day d decided from funding through d-1."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from rt_stats import evaluate, sharpe
from rt_cv import oos_summary
from rt_costs import cost_sweep, breakeven_cost
import research_budget as rb

SLEEVE = "carry"


def backtest_carry(funding_daily, cost_bps=10, k=3, thresh_bps=1.0):
    """funding_daily: daily-summed funding rate. Returns daily sleeve return series.
    Hold (long spot/short perp) when trailing k-day mean funding clears threshold."""
    f = np.asarray(funding_daily, float)
    T = f.size
    pos = np.zeros(T)
    for d in range(k, T):
        if np.nanmean(f[d - k:d]) > thresh_bps / 1e4:
            pos[d] = 1.0
    gross = pos * f                      # funding earned (short perp collects positive funding)
    turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
    cost = turn * (cost_bps / 1e4) * 2   # two legs to open/close
    return gross - cost


def run(funding=None):
    print("=" * 70, "\nCARRY (FUNDING-HARVEST) CANDIDATE", "\n" + "=" * 70)
    print("!! TAIL CAVEAT: backtest cannot model exchange blow-up / liquidation / basis gap.")
    print("   Size with conservative leverage + margin buffer. Live venue OPEN (Drift/Hyperliquid).\n")
    if funding is None:
        from rt_data import funding_daily as fd
        funding = fd("BTCUSDT", days=900)

    best = None
    for k in (2, 3, 5, 7):
        for thr in (0.0, 0.5, 1.0, 2.0):
            r = backtest_carry(funding, cost_bps=10, k=k, thresh_bps=thr)
            sr_pp = sharpe(r, 1)
            rb.log_trial(SLEEVE, {"k": k, "thresh_bps": thr, "cost_bps": 10}, sr_pp,
                         int(np.isfinite(r).sum()))
            if best is None or sr_pp > best[0]:
                best = (sr_pp, k, thr, r)
    _, k, thr, r = best
    print(f"selected: k={k}  thresh_bps={thr}")

    ts = rb.trial_sharpes(SLEEVE)
    ev = evaluate(r, trial_sharpes=ts, label=f"carry k{k} t{thr}")
    print("\nfull-sample:", {kk: round(v, 4) if isinstance(v, float) else v
                             for kk, v in ev.items()})
    print("CPCV OOS  :", oos_summary(r))
    sweep = cost_sweep(lambda c: backtest_carry(funding, c, k, thr), realistic_bps=10)
    print("cost sweep:", sweep["at_realistic"], "survives:", sweep["survives_realistic"])
    print("breakeven cost (bps):", breakeven_cost(lambda c: backtest_carry(funding, c, k, thr)))
    gates = {"DSR>0.95": ev["dsr"] > 0.95, "bootstrap P>0.80": ev["p_mean_pos"] >= 0.80,
             "survives realistic cost": sweep["survives_realistic"], "ann_sharpe>0": ev["ann_sharpe"] > 0}
    print("\nGATES:", gates)
    print("VERDICT:", "PASS (but size for fat tail) -> draft frozen spec" if all(gates.values())
          else "REJECT")
    return r


if __name__ == "__main__":
    run()
