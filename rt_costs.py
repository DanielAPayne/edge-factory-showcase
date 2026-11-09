"""Cost sweep. The OBI sleeve died here (edge at 2bps, gone by 5bps). Any survivor must
clear bootstrap P>0.80 AND positive Sharpe at the REALISTIC cost, not the idealized one."""
import numpy as np
from rt_stats import sharpe, bootstrap_pmean_block


def cost_sweep(returns_fn, grid_bps=(0, 2, 5, 10, 20, 30, 50), realistic_bps=20, ann=252):
    """returns_fn(cost_bps) -> per-period return array. Reports degradation across the grid."""
    rows = []
    for c in grid_bps:
        r = np.asarray(returns_fn(c), float)
        rows.append({"cost_bps": c, "ann_sharpe": round(sharpe(r, ann), 3),
                     "mean_bps": round(1e4 * np.nanmean(r), 3),
                     "p_pos": round(bootstrap_pmean_block(r, 2000), 3)})
    real = next((x for x in rows if x["cost_bps"] >= realistic_bps), rows[-1])
    return {"sweep": rows, "realistic_cost": realistic_bps, "at_realistic": real,
            "survives_realistic": bool(real["ann_sharpe"] > 0 and real["p_pos"] >= 0.80)}


def breakeven_cost(returns_fn, hi_bps=200):
    """Smallest cost (bps) at which mean return crosses <= 0. Margin of safety."""
    lo, hi = 0.0, float(hi_bps)
    if np.nanmean(returns_fn(lo)) <= 0:
        return 0.0
    for _ in range(30):
        mid = (lo + hi) / 2
        if np.nanmean(returns_fn(mid)) > 0: lo = mid
        else: hi = mid
    return round((lo + hi) / 2, 2)
