"""Offline smoke test. Runs every module on synthetic data (FCP_OFFLINE=1) to catch bugs
before the operator wires real data. NOT a validation of any edge — just plumbing.
Run: FCP_OFFLINE=1 python3 smoke_test.py"""
import os
os.environ["FCP_OFFLINE"] = "1"
import numpy as np
np.random.seed(0)

import rt_stats as S
import rt_cv as CV
import rt_costs as C
import research_budget as rb
import breakers as B
import decay_monitor as D
import combine as CM

fails = []


def check(name, cond):
    print(f"[{'ok' if cond else 'FAIL'}] {name}")
    if not cond: fails.append(name)


# rt_stats
rng = np.random.default_rng(1)
good = rng.normal(0.001, 0.02, 1500)      # mild positive edge
noise = rng.normal(0.0, 0.02, 1500)
check("sharpe positive on good series", S.sharpe(good, 252) > 0)
check("psr in [0,1]", 0 <= S.psr(good, 0) <= 1)
check("dsr in [0,1]", 0 <= S.deflated_sharpe(good, n_trials=50, var_trials=0.002) <= 1)
check("bootstrap P in [0,1]", 0 <= S.bootstrap_pmean_block(good, 1000) <= 1)
check("psr(good) > psr(-good)", S.psr(good, 0) > S.psr(-good, 0))
check("max_dd in [0,1]", 0 <= S.max_drawdown(good) <= 1)
ev = S.evaluate(good, n_trials=30, var_trials=0.002, label="t") if False else S.evaluate(good)
check("evaluate returns dict", isinstance(ev, dict) and "dsr" in ev)

# rt_cv
sp = list(CV.purged_kfold_splits(500, k=6, purge=2, embargo=3))
check("purged kfold yields 6", len(sp) == 6)
check("kfold train/test disjoint", all(len(set(tr) & set(te)) == 0 for tr, te in sp))
cp = list(CV.cpcv_splits(500, n_groups=6, n_test=2))
check("cpcv yields C(6,2)=15", len(cp) == 15)
check("cpcv disjoint", all(len(set(tr) & set(te)) == 0 for tr, te in cp))
osum = CV.oos_summary(good)
check("oos_summary has paths", osum["n_paths"] > 0)

# rt_costs
sweep = C.cost_sweep(lambda c: good - c / 1e4)  # cost erodes mean
check("cost_sweep monotone-ish", sweep["sweep"][0]["mean_bps"] > sweep["sweep"][-1]["mean_bps"])
check("breakeven cost positive", C.breakeven_cost(lambda c: good - c / 1e4) > 0)

# research_budget (temp db)
rb.DB = "/tmp/_rb_smoke.db"
if os.path.exists(rb.DB): os.remove(rb.DB)
rb.log_trial("x", {"a": 1}, 0.05, 1500)
rb.log_trial("x", {"a": 2}, 0.07, 1500)
check("budget logs trials", rb.summary("x")["n_trials"] == 2)
check("budget var>0", rb.summary("x")["var_sr_pp"] > 0)

# sleeves on synthetic
import xsmom_candidate as XS
import carry_candidate as CR
closes = np.column_stack([S_ := 100 * np.cumprod(1 + rng.normal(0.0005, 0.03, 600))
                          for _ in range(12)])
xr = XS.backtest_xsmom(closes, lookback=30, q=0.2, cost_bps=20)
check("xsmom returns length T", len(xr) == 600)
check("xsmom finite", np.isfinite(xr).all())
fund = np.clip(rng.normal(0.0003, 0.0006, 700), -0.003, 0.004)
cr = CR.backtest_carry(fund, cost_bps=10, k=3, thresh_bps=1.0)
check("carry returns length T", len(cr) == 700)
check("carry finite", np.isfinite(cr).all())

# combine
a = rng.normal(0.0006, 0.02, 800)
b = 0.3 * a + rng.normal(0.0004, 0.018, 800)
cc = rng.normal(0.0005, 0.006, 800)
rep, res = CM.diversification_report({"trend": a, "xsmom": b, "carry": cc})
check("combine port length", len(res["port"]) == 800)
check("combine corr shape 3x3", res["corr"].shape == (3, 3))
check("diversification_report has PORTFOLIO", "PORTFOLIO" in rep)

# breakers
dd = B.DrawdownBreaker(0.15, 0.25)
g1 = dd.update(100); g2 = dd.update(120); g3 = dd.update(120 * 0.84); g4 = dd.update(120 * 0.74)
check("breaker full gross at peak", g2 == 1.0)
check("breaker halves at -16%", g3 == 0.5)
check("breaker flat at -26% latched", g4 == 0.0 and dd.latched_flat)
check("breaker stays flat after recovery", dd.update(125) == 0.0)
dd.rearm(); check("breaker rearm restores", dd.update(100) == 1.0)
cmix = B.CorrelationMonitor(window=20)
gc = 1.0
for _ in range(25):
    gc, mpc = cmix.update(rng.normal(0, 1, 3))
check("corr monitor returns gross in (0,1]", 0 < gc <= 1.0)
rf = B.RuinFloor(50)
check("ruin floor trips under floor", rf.update(40) is True)
check("ruin floor ok above floor", rf.update(60) is False)
gg, info = B.combined_gross(40, rng.normal(0, 1, 3), dd, cmix, rf)
check("combined_gross flat at ruin", gg == 0.0)

# decay
cal = D.calibrate(good)
cu = D.CusumDecay(expected_mu=cal["expected_mu"], vol=cal["vol"])
for x in np.full(50, -0.05):       # persistent losses -> should trip
    cu.update(x)
check("cusum trips on persistent loss", cu.tripped)
cu2 = D.CusumDecay(expected_mu=float(good.mean()) * 0.5, vol=float(good.std(ddof=1)))
for x in good[:120]:
    cu2.update(x)
check("cusum stays OK on healthy series", not cu2.tripped)

print("\n" + ("ALL PASS" if not fails else f"FAILURES: {fails}"))
exit(1 if fails else 0)
