"""Research budget — the multiple-testing accountant. EVERY backtest trial is logged here.
The more candidates you test, the higher the bar a survivor must clear (fed into DSR via
expected_max_sharpe). This is what stops you from cherry-picking a lucky run.

Stores sr_pp = PER-PERIOD Sharpe (units required by deflated_sharpe)."""
import sqlite3, time, json, hashlib, os
import numpy as np

DB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "research_budget.db")


def _conn():
    c = sqlite3.connect(DB)
    c.execute("""CREATE TABLE IF NOT EXISTS trials(
        ts REAL, sleeve TEXT, phash TEXT, params TEXT,
        sr_pp REAL, n_obs INT, ann INT, note TEXT)""")
    return c


def log_trial(sleeve, params, sr_pp, n_obs, ann=252, note=""):
    ph = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:12]
    with _conn() as c:
        c.execute("INSERT INTO trials VALUES (?,?,?,?,?,?,?,?)",
                  (time.time(), sleeve, ph, json.dumps(params, sort_keys=True),
                   float(sr_pp), int(n_obs), int(ann), note))
    return ph


def trial_sharpes(sleeve=None):
    with _conn() as c:
        if sleeve is None:
            rows = c.execute("SELECT sr_pp FROM trials").fetchall()
        else:
            rows = c.execute("SELECT sr_pp FROM trials WHERE sleeve=?", (sleeve,)).fetchall()
    return np.array([r[0] for r in rows], float)


def summary(sleeve=None):
    s = trial_sharpes(sleeve)
    return {"n_trials": int(s.size),
            "var_sr_pp": float(s.var(ddof=1)) if s.size > 1 else 0.0,
            "max_sr_pp": float(s.max()) if s.size else 0.0}


if __name__ == "__main__":
    import sys
    print(summary(sys.argv[1] if len(sys.argv) > 1 else None))
