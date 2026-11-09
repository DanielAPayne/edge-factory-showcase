"""Live edge-decay detection. Edges die; the ultimate system retires them ITSELF before they
bleed capital. One-sided CUSUM (in STANDARDIZED units) on (expected - realized) per-period
return per sleeve. When accumulated standardized shortfall breaches h_std, the sleeve is
auto-demoted to PAPER (stop allocating capital).

Standardized CUSUM (Page): z_t = (expected_mu - r_t)/vol ;  S_t = max(0, S_{t-1} + z_t - k_std).
k_std = reference value (half the shift you want to detect, in sigmas). h_std = decision limit.
k_std=0.5, h_std=5.0 -> in-control ARL ~ hundreds of steps (rare false alarms), detects a
sustained ~1-sigma/period degradation quickly. This is the standard, well-behaved calibration.

expected_mu: the CONSERVATIVE per-period mean you priced the sleeve at (e.g. backtest mean*0.5)."""
import numpy as np


class CusumDecay:
    def __init__(self, expected_mu, vol, k_std=0.5, h_std=5.0):
        self.mu = expected_mu
        self.vol = vol if vol > 0 else 1e-6
        self.k_std, self.h_std = k_std, h_std
        self.S = 0.0
        self.tripped = False
        self.n = 0

    def update(self, realized_return):
        z = (self.mu - realized_return) / self.vol      # >0 means underperformance
        self.S = max(0.0, self.S + z - self.k_std)
        self.n += 1
        if self.S > self.h_std:
            self.tripped = True
        return {"S": round(self.S, 4), "tripped": self.tripped, "n": self.n}

    def state(self):
        return "DEMOTE_TO_PAPER" if self.tripped else "OK"

    def reset(self):
        self.S = 0.0; self.tripped = False; self.n = 0


def calibrate(backtest_returns, conservatism=0.5):
    """Derive (expected_mu, vol) from a backtest series, mean discounted for honesty."""
    r = np.asarray(backtest_returns, float); r = r[np.isfinite(r)]
    mu = float(r.mean()) * conservatism
    vol = float(r.std(ddof=1)) if r.size > 1 else 0.02
    return {"expected_mu": mu, "vol": vol}
