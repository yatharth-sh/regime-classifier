"""Phase 3: forward-looking regime labels (next H trading days)."""
import numpy as np
import pandas as pd

from .config import H, REGIMES


def forward_stats(spy: pd.Series, h: int = H):
    fwd_ret = spy.shift(-h) / spy - 1
    # std of daily returns on days t+1..t+h, annualised
    fwd_vol = spy.pct_change().rolling(h).std().shift(-h) * np.sqrt(252)
    return fwd_ret, fwd_vol


def make_labels(spy: pd.Series, train_end: str, vol_q: float = 0.80, h: int = H) -> pd.Series:
    """Stress if fwd vol > train-period quantile; else Bull if fwd ret > 0 else Bear.

    The threshold uses only days whose forward window ends on/before train_end,
    so no test-period information enters the cut-off.
    """
    fwd_ret, fwd_vol = forward_stats(spy, h)
    vol_cut = fwd_vol.loc[:train_end].iloc[:-h].dropna().quantile(vol_q)

    y = pd.Series(np.where(fwd_ret > 0, "Bull", "Bear"), index=spy.index, dtype=object)
    y[fwd_vol > vol_cut] = "Stress"
    y[fwd_ret.isna() | fwd_vol.isna()] = None       # last h days have no label
    return y.dropna().map(REGIMES).astype(int)
