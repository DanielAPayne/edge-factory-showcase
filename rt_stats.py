"""Research-integrity stats. PSR + Deflated Sharpe (Bailey & Lopez de Prado), block bootstrap.

UNITS RULE: PSR / DSR work in PER-PERIOD Sharpe (e.g. daily). The trial Sharpes you
feed deflated_sharpe() MUST also be per-period. research_budget stores sr_pp (per-period).
Annualize ONLY for human reporting via sharpe(r, 252).
"""
import numpy as np
from math import erf, sqrt, log, e as _E

_GAMMA = 0.5772156649015329  # Euler-Mascheroni


def _Phi(x):
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _Phi_inv(p):  # inverse normal CDF, Acklam rational approx (~1e-9)
    if p <= 0.0: return -np.inf
    if p >= 1.0: return np.inf
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = sqrt(-2 * log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    if p > phigh:
        q = sqrt(-2 * log(1 - p))
        return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
    q = p - 0.5; r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)


def _clean(returns):
    r = np.asarray(returns, float)
    return r[np.isfinite(r)]


def sharpe(returns, periods=1):
    r = _clean(returns)
    if r.size < 2: return 0.0
    s = r.std(ddof=1)
    return float((r.mean() / s) * sqrt(periods)) if s > 0 else 0.0


def _skew(r):
    s = r.std(ddof=0)
    return float(np.mean(((r - r.mean()) / s) ** 3)) if s > 0 else 0.0


def _kurt(r):  # non-excess (normal = 3)
    s = r.std(ddof=0)
    return float(np.mean(((r - r.mean()) / s) ** 4)) if s > 0 else 3.0


def psr(returns, sr_benchmark=0.0):
    """Probabilistic Sharpe Ratio: P(true per-period SR > sr_benchmark), skew/kurt adjusted."""
    r = _clean(returns); n = r.size
    if n < 3: return 0.0
    sr = sharpe(r, 1)
    sk, ku = _skew(r), _kurt(r)
    denom = sqrt(max(1e-12, 1 - sk * sr + ((ku - 1) / 4.0) * sr * sr))
    z = (sr - sr_benchmark) * sqrt(n - 1) / denom
    return _Phi(z)


def expected_max_sharpe(trial_sharpes=None, n_trials=None, var_trials=None):
    """E[max SR] under the null across N independent trials (per-period units).
    Pass the array of per-period trial Sharpes, OR (n_trials, var_trials)."""
    if trial_sharpes is not None:
        ts = _clean(trial_sharpes); N = ts.size
        v = float(ts.var(ddof=1)) if N > 1 else 0.0
    else:
        N = int(n_trials or 0); v = float(var_trials or 0.0)
    if N < 2 or v <= 0: return 0.0
    z1 = _Phi_inv(1 - 1.0 / N)
    z2 = _Phi_inv(1 - 1.0 / (N * _E))
    return float(sqrt(v) * ((1 - _GAMMA) * z1 + _GAMMA * z2))


def deflated_sharpe(returns, trial_sharpes=None, n_trials=None, var_trials=None):
    """DSR = PSR(returns, benchmark = E[max SR under null]). Gate: pass if > 0.95.
    Demanding by design: more trials => higher bar => marginal edges correctly rejected."""
    sr_star = expected_max_sharpe(trial_sharpes, n_trials, var_trials)
    return psr(returns, sr_benchmark=sr_star)


def bootstrap_pmean_block(returns, n_boot=10000, avg_block=5, seed=0):
    """P(mean > 0) via stationary (Politis-Romano) block bootstrap. Respects autocorrelation."""
    r = _clean(returns); n = r.size
    if n < 2: return 0.0
    rng = np.random.default_rng(seed); p = 1.0 / avg_block
    means = np.empty(n_boot)
    for b in range(n_boot):
        out = np.empty(n); i = 0; start = int(rng.integers(0, n))
        while i < n:
            out[i] = r[start]; i += 1
            start = int(rng.integers(0, n)) if rng.random() < p else (start + 1) % n
        means[b] = out.mean()
    return float((means > 0).mean())


def max_drawdown(returns):
    eq = np.cumprod(1 + _clean(returns))
    if eq.size == 0: return 0.0
    peak = np.maximum.accumulate(eq)
    return float((1 - eq / peak).max())


def evaluate(returns, trial_sharpes=None, ann=252, label=""):
    """Full gauntlet snapshot for one candidate's return series."""
    r = _clean(returns)
    return {
        "label": label, "n": int(r.size),
        "ann_sharpe": sharpe(r, ann),
        "ann_return": float((1 + r.mean()) ** ann - 1) if r.size else 0.0,
        "ann_vol": float(r.std(ddof=1) * sqrt(ann)) if r.size > 1 else 0.0,
        "max_dd": max_drawdown(r),
        "skew": _skew(r), "kurt": _kurt(r),
        "p_mean_pos": bootstrap_pmean_block(r, 5000),
        "psr_vs_0": psr(r, 0.0),
        "dsr": deflated_sharpe(r, trial_sharpes=trial_sharpes),
    }
