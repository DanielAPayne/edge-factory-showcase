"""Runtime risk architecture — decides SURVIVAL, not returns. Mechanical, zero discretion.
These run in the LIVE/SHADOW execution loop, not in research. They gate gross exposure.

Composition: final_gross = DrawdownBreaker * CorrelationMonitor, and RuinFloor can force flat.
"""
import numpy as np


class DrawdownBreaker:
    """Latched. -soft -> halve gross; -hard -> flat and STAY flat until manual rearm()."""
    def __init__(self, soft=0.15, hard=0.25):
        self.soft, self.hard = soft, hard
        self.peak = None
        self.latched_flat = False

    def update(self, equity):
        self.peak = equity if self.peak is None else max(self.peak, equity)
        dd = 0.0 if self.peak == 0 else 1 - equity / self.peak
        if dd >= self.hard:
            self.latched_flat = True
        if self.latched_flat:
            return 0.0
        return 0.5 if dd >= self.soft else 1.0

    def rearm(self):
        self.latched_flat = False
        self.peak = None


class CorrelationMonitor:
    """Cuts gross when realized cross-sleeve correlation spikes toward 1 (diversification
    failing exactly when you need it). Feed the per-step matrix of sleeve returns."""
    def __init__(self, window=30, warn=0.6, crisis=0.8):
        self.window, self.warn, self.crisis = window, warn, crisis
        self.buf = []

    def update(self, sleeve_returns_row):
        self.buf.append(np.asarray(sleeve_returns_row, float))
        if len(self.buf) > self.window:
            self.buf.pop(0)
        if len(self.buf) < max(10, self.window // 2):
            return 1.0, 0.0
        M = np.vstack(self.buf)
        if M.shape[1] < 2:
            return 1.0, 0.0
        c = np.corrcoef(M.T)
        mpc = float(np.nan_to_num(c[np.triu_indices(M.shape[1], 1)]).mean())
        if mpc >= self.crisis:
            return 0.5, mpc
        if mpc >= self.warn:
            return 0.75, mpc
        return 1.0, mpc


class RuinFloor:
    """Hard untouchable floor. At/under floor -> force flat, full stop. Non-negotiable."""
    def __init__(self, floor):
        self.floor = floor

    def update(self, equity):
        return equity <= self.floor  # True == force flat


def combined_gross(equity, sleeve_returns_row, dd: DrawdownBreaker,
                   cm: CorrelationMonitor, rf: RuinFloor):
    if rf.update(equity):
        return 0.0, {"reason": "ruin_floor"}
    g_dd = dd.update(equity)
    g_cm, mpc = cm.update(sleeve_returns_row)
    return g_dd * g_cm, {"g_dd": g_dd, "g_corr": g_cm, "mean_pair_corr": round(mpc, 3),
                         "latched_flat": dd.latched_flat}
