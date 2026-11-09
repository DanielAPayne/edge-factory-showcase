"""Purged K-Fold + Combinatorial Purged CV (Lopez de Prado). Single OOS splits are
themselves overfittable; these produce a DISTRIBUTION of OOS results.

purge   = bars dropped on each side of a test block (>= holding period). Kills boundary leakage.
embargo = bars dropped AFTER a test block (serial-correlation buffer)."""
import numpy as np
from itertools import combinations


def purged_kfold_splits(n, k=6, purge=1, embargo=0):
    idx = np.arange(n)
    for f in np.array_split(idx, k):
        t0, t1 = int(f[0]), int(f[-1])
        test = np.arange(t0, t1 + 1)
        left = np.arange(0, max(0, t0 - purge))
        right = np.arange(min(n, t1 + 1 + embargo), n)
        train = np.concatenate([left, right])
        yield train, test


def cpcv_splits(n, n_groups=6, n_test=2, purge=1, embargo=0):
    """All C(n_groups, n_test) test-group combinations -> many train/test paths."""
    groups = np.array_split(np.arange(n), n_groups)
    for combo in combinations(range(n_groups), n_test):
        test = np.sort(np.concatenate([groups[g] for g in combo]))
        excluded = set(test.tolist())
        for g in combo:
            g0, g1 = int(groups[g][0]), int(groups[g][-1])
            excluded.update(range(max(0, g0 - purge), g0))
            excluded.update(range(g1 + 1, min(n, g1 + 1 + embargo)))
        train = np.array([i for i in range(n) if i not in excluded], dtype=int)
        yield train, test


def run_oos(daily_returns, splits, ann=252):
    """Apply pre-computed daily returns over CV splits; return per-split OOS Sharpes.
    daily_returns: full-sample series. We only score the TEST indices of each split
    (params are assumed fixed; this validates stability of the realized edge, not refit)."""
    from rt_stats import sharpe
    r = np.asarray(daily_returns, float)
    out = []
    for _, test in splits:
        seg = r[test]
        seg = seg[np.isfinite(seg)]
        if seg.size >= 5:
            out.append(sharpe(seg, ann))
    return np.array(out, float)


def oos_summary(daily_returns, n_groups=6, n_test=2, ann=252):
    s = run_oos(daily_returns, list(cpcv_splits(len(daily_returns), n_groups, n_test)), ann)
    if s.size == 0:
        return {"n_paths": 0, "mean": 0.0, "min": 0.0, "p_pos": 0.0}
    return {"n_paths": int(s.size), "mean": float(s.mean()), "median": float(np.median(s)),
            "min": float(s.min()), "max": float(s.max()), "p_pos": float((s > 0).mean())}
