"""Synthetic regime-switching prices used only by the leakage tests (works offline).
Never report results from this data."""
import numpy as np
import pandas as pd

from src.config import TICKERS, SECTORS


def make_synthetic(start="2007-06-01", end="2026-09-30", seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    n = len(idx)
    state = np.zeros(n, dtype=int)
    for i in range(1, n):                                   # sticky 3-state chain
        state[i] = state[i-1] if rng.random() < 0.97 else rng.integers(0, 3)
    mu = np.array([0.0007, -0.0003, -0.001]); sig = np.array([0.007, 0.010, 0.025])
    mkt = rng.normal(mu[state], sig[state])
    close = pd.DataFrame(index=idx, columns=TICKERS, dtype=float)
    for t in TICKERS:
        if t == "^VIX":
            close[t] = 12 + 800 * pd.Series(sig[state], index=idx).rolling(5, min_periods=1).mean() - 5 + rng.normal(0, 1, n)
        elif t in ("^TNX", "^IRX"):
            close[t] = 2 + np.cumsum(rng.normal(0, 0.01, n)) * (1 if t == "^TNX" else 0.6) + 1
        else:
            beta = 0.2 if t in ("TLT", "SHY", "GLD", "UUP") else 1.0
            r = beta * mkt + rng.normal(0, 0.004, n)
            close[t] = 100 * np.exp(np.cumsum(r))
    close["^VIX"] = close["^VIX"].clip(lower=9)
    volume = pd.DataFrame({t: rng.lognormal(15, 0.3, n) * (1 + 3 * (state == 2)) for t in TICKERS}, index=idx)
    return close, volume
