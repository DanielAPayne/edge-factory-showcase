"""Portfolio combiner. Blends sleeve return series via inverse-vol (risk-parity-ish) weights,
scales to a target portfolio vol, applies FRACTIONAL KELLY (1/4-1/2) as a gross cap.

The whole point of the transformation lives here: if sleeve drivers truly differ (timing /
relative-value / carry), portfolio Sharpe should exceed the best single sleeve. If it does
NOT, the sleeves are too correlated and you have not actually diversified — fix that first.

Full Kelly on a mis-estimated edge is a ruin machine; default kelly=0.5. No-lookahead:
weights at t use returns through t-1 only."""
import numpy as np


def combine(sleeves: dict, target_vol=0.30, vt_window=60, kelly=0.5, w_cap=0.6):
    names = list(sleeves)
    L = min(len(sleeves[n]) for n in names)
    M = np.column_stack([np.asarray(sleeves[n], float)[-L:] for n in names])  # (T, S)
    T, S = M.shape
    W = np.zeros((T, S))
    for t in range(T):
        past = M[max(0, t - vt_window):t]
        if past.shape[0] < 10:
            W[t] = 1.0 / S; continue
        vol = past.std(axis=0, ddof=1) * np.sqrt(252)
        iv = np.where(vol > 0, 1.0 / vol, 0.0)
        if iv.sum() == 0:
            W[t] = 1.0 / S; continue
        w = iv / iv.sum()
        w = np.minimum(w, w_cap)
        s = w.sum()
        W[t] = w / s if s > 0 else np.full(S, 1.0 / S)
    port_u = np.nansum(W * M, axis=1)
    scal = np.full(T, kelly)
    for t in range(T):
        past = port_u[max(0, t - vt_window):t]
        if past.size >= 10:
            v = past.std(ddof=1) * np.sqrt(252)
            scal[t] = min(kelly, (target_vol / v) * kelly) if v > 0 else kelly
    port = port_u * scal
    corr = np.corrcoef(M.T) if S > 1 else np.array([[1.0]])
    return {"port": port, "weights": W, "names": names, "corr": corr,
            "mean_pairwise_corr": float(corr[np.triu_indices(S, 1)].mean()) if S > 1 else 0.0}


def diversification_report(sleeves: dict, **kw):
    from rt_stats import sharpe, max_drawdown
    res = combine(sleeves, **kw)
    out = {n: {"ann_sharpe": round(sharpe(sleeves[n], 252), 3),
               "max_dd": round(max_drawdown(sleeves[n]), 3)} for n in sleeves}
    out["PORTFOLIO"] = {"ann_sharpe": round(sharpe(res["port"], 252), 3),
                        "max_dd": round(max_drawdown(res["port"]), 3)}
    best = max(sharpe(sleeves[n], 252) for n in sleeves)
    out["diversification_works"] = bool(sharpe(res["port"], 252) > best)
    out["mean_pairwise_corr"] = round(res["mean_pairwise_corr"], 3)
    return out, res


if __name__ == "__main__":
    # synthetic demo
    rng = np.random.default_rng(0); n = 800
    a = rng.normal(0.0006, 0.02, n)
    b = 0.3 * a + rng.normal(0.0004, 0.018, n)
    c = rng.normal(0.0005, 0.006, n)
    rep, _ = diversification_report({"trend": a, "xsmom": b, "carry": c})
    print(rep)
