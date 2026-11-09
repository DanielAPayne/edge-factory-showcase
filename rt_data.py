"""Data layer — RUNS ON THE OPERATOR'S MAC (this container has no exchange network).
DATED-first: returns (dates, values) so forward-paper ledgers can key on date.

Spot klines: reuses binance_us_adapter klines if it returns standard kline rows, else
Binance.US public REST. Funding: Binance.US has NO perps -> public perps-venue history for
RESEARCH ONLY (live perp venue is OPEN: Drift / Hyperliquid). NO credentials, NO orders.

set FCP_OFFLINE=1 to force deterministic synthetic data (smoke tests, no network)."""
import os, time, hashlib, datetime as dt
import numpy as np

OFFLINE = os.environ.get("FCP_OFFLINE") == "1"


def _today():
    return dt.datetime.now(dt.timezone.utc).date()


def _synth_dates(n):
    end = _today()
    return [(end - dt.timedelta(days=n - 1 - i)).isoformat() for i in range(n)]


def _stable_seed(s):
    return int(hashlib.sha1(s.encode()).hexdigest(), 16) % (2**31)


def _synth_closes(n, seed=0, mu=0.0008, sig=0.035):
    rng = np.random.default_rng(seed)
    return 100 * np.cumprod(1 + rng.normal(mu, sig, n))


def _parse_klines(rows):
    dates, closes = [], []
    for k in rows:
        ot = int(k[0])
        dates.append(dt.datetime.fromtimestamp(ot / 1000, dt.timezone.utc).date().isoformat())
        closes.append(float(k[4]))
    return dates, np.array(closes, float)


def _rest_klines_dated(symbol, days):
    import urllib.request, json
    sym = symbol.replace("-", "").replace("/", "").upper()
    url = f"https://api.binance.us/api/v3/klines?symbol={sym}&interval=1d&limit={min(1000, days)}"
    with urllib.request.urlopen(url, timeout=30) as r:
        rows = json.load(r)
    return _parse_klines(rows)


def daily_closes_dated(symbol, days=1200, retries=6):
    if OFFLINE:
        return _synth_dates(days), _synth_closes(days, seed=_stable_seed(symbol))
    last = None
    for _ in range(retries):
        try:
            try:
                import sys
                sys.path.insert(0, os.path.expanduser("~/.fcp"))
                import binance_us_adapter as ad  # noqa
                for fn in ("get_klines", "fetch_klines", "public_klines", "klines"):
                    if hasattr(ad, fn):
                        return _parse_klines(getattr(ad, fn)(symbol, days))
            except Exception:
                pass
            return _rest_klines_dated(symbol, days)
        except Exception as e:
            last = e; time.sleep(20)
    raise RuntimeError(f"klines failed for {symbol}: {last}")


def closes_matrix_dated(symbols, days=1200):
    """Align symbols on the union of dates (NaN before listing)."""
    per = [daily_closes_dated(s, days) for s in symbols]
    alld = sorted(set().union(*[set(d) for d, _ in per]))
    idx = {d: i for i, d in enumerate(alld)}
    M = np.full((len(alld), len(symbols)), np.nan)
    for j, (d, c) in enumerate(per):
        for dd, cc in zip(d, c):
            M[idx[dd], j] = cc
    return alld, M, list(symbols)


def funding_daily_dated(symbol="BTCUSDT", days=900):
    if OFFLINE:
        rng = np.random.default_rng(7)
        return _synth_dates(days), np.clip(rng.normal(0.0003, 0.0006, days), -0.003, 0.004)
    import urllib.request, json, collections
    out, end, base, need = [], None, "https://fapi.binance.com/fapi/v1/fundingRate", days * 3
    while len(out) < need:
        url = f"{base}?symbol={symbol}&limit=1000" + (f"&endTime={end}" if end else "")
        with urllib.request.urlopen(url, timeout=30) as r:
            chunk = json.load(r)
        if not chunk:
            break
        out = chunk + out
        end = chunk[0]["fundingTime"] - 1
        if len(chunk) < 1000:
            break
    by = collections.OrderedDict()
    for x in out:
        d = dt.datetime.fromtimestamp(x["fundingTime"] / 1000, dt.timezone.utc).date().isoformat()
        by[d] = by.get(d, 0.0) + float(x["fundingRate"])
    items = list(by.items())[-days:]
    return [k for k, _ in items], np.array([v for _, v in items], float)


# ---- back-compat wrappers (candidate scripts use these; dates dropped) ----
def daily_closes(symbol, days=1200, retries=6):
    return daily_closes_dated(symbol, days, retries)[1]


def closes_matrix(symbols, days=1200):
    _, M, s = closes_matrix_dated(symbols, days)
    return M, s


def funding_daily(symbol="BTCUSDT", days=900):
    return funding_daily_dated(symbol, days)[1]
